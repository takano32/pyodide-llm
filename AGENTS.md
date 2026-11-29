# AGENTS

このリポジトリで作業する人と AI エージェントへの引き継ぎ書。会話の文脈なしで読めるように書いてある。
これからやる作業は [TASKS.md](TASKS.md) にある。

**ここに書くのは、次に手を入れる人が誤らないために知っていなければならないことだけ**: 決まり、いまの形、物を足す手順、落とし穴、設計の訳になっている決定と実測。済んだ回に何をしたか（数えた数・壊し方の数・run の ID・その回の形）は TASKS.md・`tasks/T番号.md` と git の履歴に書く。

蒸留の記録: 2026-10-01（約 20 万字 → 14 万字）、2026-10-08（約 31 万字 → 14 万字）、2026-10-13（T500、約 42.7 万字 → 15.5 万字）、2026-10-24（T569、約 21.2 万字 → 13 万字。モデルごとの実測と、経緯の語りを畳んだ）、2026-11-12（T658、約 19.9 万字 → 約 9.6 万字。削らずに細部を `docs/notes/adding/`・`docs/notes/learned/`・`docs/notes/layout.md`・`docs/notes/tests-and-tools.md`・`docs/notes/owner-instructions-history.md`・`docs/notes/pitfalls.md` に移し、ここからそこを指す）。削った細かい数字と経緯は、蒸留の前の全文（5 回目の前は `git show 2fe042ad:AGENTS.md`、4 回目の前は `git show f1ee5020:AGENTS.md`、3 回目の前は `git show f5ed72d5:AGENTS.md`）と、`docs/notes/` のタスクごとの記録と、`tasks/` にある。

**前の版の節の名前**: コードのコメントと過去の記録が「リファクタリングの決まり」とその中の「…とき」の項（「層の部品を作るときに選ぶ」「カーネルを登録簿から引くとき」「計画を値にして渡すとき」「失敗を捕まえて黙るとき」など）や、落とし穴の「形式を変えるとき」「家族を足すとき」を指していたら、それは「設計の決まり（いまの形）」と「物を足す手順」の同じ話の項。「現在の構成」の 3 つの試験の表（「試験の土台と、分け合う道具」「検査」「全部の組・CI・手で回す道具」）は「試験と道具」の 1 つの表に、「GGUF の型（取り込みの型）・…」は「GGUF の型・…」にした。ほかの節は同じ名前のまま。「物を足す手順」の各項はいまは索引で、コメントが指す項の中の番号（「モデルを一覧に足す」の 3 など）は `docs/notes/adding/` の同じ見出しの全文の番号。

## 作業の決まり

- 着手前にこのファイルの「方針」「設計の決まり」「落とし穴」「検証手順」を読む。細部は節ごとのリンク先を、触る所だけ読む。物を足すなら「物を足す手順」のその項を。新しい開発機では先に [docs/notes/dev-setup.md](docs/notes/dev-setup.md)。
- **役割と進め方**: (1) **実装はすべて Opus 5.5 の medium**（2026-10-01、持ち主）。(2) **レビューは別の会話の Sonnet 5.5 の high**（2026-11-12、持ち主「レビューは Sonnet high で行うようにしよう」。WebGPU の `shader-reviewer` も high。2026-10-09〜11-11 は WebGPU のほかは low。`.claude/agents/` の定義で固定。新規のサブエージェントは別の会話として数える）。(3) **直列に、同期的に**: タスクは 1 つずつ、実装 → 確かめ（手元か CI）→ レビュー → 直し → 本線 → デプロイ → 次（2026-10-08。サブエージェントを並べない）。レビュー担当には CI の run の ID とログか、手元の試験の結果を渡す。進め方は [docs/notes/review-by-opus.md](docs/notes/review-by-opus.md)、観点は TASKS.md の冒頭の 5 つ。**レビューだけのタスク**（T638 の形: タスクの差分でなく、本線のいまのコードを領域ごとに見て、リファクタリングの案をタスクの形で出す）は `refactor-reviewer`（Fable 5.1 の max）を領域ごとに並べて回す（2026-11-04、持ち主「新しくレビューだけのタスクを追加して、それに Fable max を使いたい」）。**Fable はタスクを書き出すだけで、リファクタリングはしない**（2026-11-04、持ち主「Fable はタスクを書き出して あとで Opus が処理する方針に変えたい」）: 製品のコードは変えず、報告は `.tmp/` に台帳の形で。案に番号を付けて台帳に積むのは取りまとめ役で、実装は後でふつうのタスクとして Opus 5.5 の medium が台帳の順に（上の (1)〜(3) のとおり）。タスクごとのレビューは上の (2) のまま。過去の記録の「レビュー（Opus xhigh / Fable / Sonnet max・low、…）」はその頃の形。
- **タスクの状態**は `未着手` → `進行中` → `反映済み`（本線に入れてデプロイした）→ 完了。「レビュー（Sonnet high、日付）: …」の 1 行が付いて本線に入っていれば完了。レビューの直しはそのタスクの番号のコミットで。**済んだタスクは `tasks/T番号.md` に移す**（2026-10-15。子タスクは親のファイルに。状態を「完了」にしたら `python tests/ledger.py split` が移し、TASKS.md の頭の目次と `tasks/README.md` を見出しから作り直す。目次は手で書かない: 軽い組の `ledger.py --check` がずれを落とす。古い 1 行ずつの一覧は `tasks/done-list.md`）。見た目のタスク（`[描画]`）は `preview.yml` で画面を撮って持ち主が見る。
- **手元の試験で足りるなら CI を省く**（2026-10-10）。触った所を手元の試験（pytest・smoke・守りの網・軽い組・作り物と小さいモデル・実ブラウザの Chrome）が全部踏むなら、それで本線に入れる。**判断は書く**: 報告と TASKS.md に「CI を省いた。訳: …」か「CI を回した。訳: …は手元で見られない」の 1 行。CI が要るのは WebGPU の道、GB 級のモデルの枝、Firefox・WebKit だけの違い、1 トークン・1 ブロックの道の速さ、x86-64 だけのカーネルで、そのときも要る 1 本だけ。省いて入れたものが毎晩の組で落ちたら、その判断を誤りとして記録して線を直す。
- **自明な変更に CI を回さない**（2026-10-10）: 記録と文書だけ・コメント・手元で回せた道具の小さな直し・手元で通ったレビューの小さな直し。**1 つのブランチの CI は、実装が済んだ時に 1 回**。`models.yml` はページに届くものが変わったデプロイの後だけ。記録だけの push はデプロイも走らない（`deploy.yml` の `paths-ignore`: `*.md` と `docs/`）。
- **記録**: 新しく分かった決定・実測値・落とし穴・手順の変更は、**同じコミットでこのファイルに足す**（語りは TASKS.md に。ここは「いまの形」を書き直す形で、「T○○ から」の追記を重ねない）。git の履歴で分かることは書かない。推測で数値を書かない。測っていないものは「未計測」。
- **コミットはタスク（子タスクなら `T359.4: …`）ごとに分け、別のタスクの変更を混ぜない**。英語の命令形の件名。1 つのタスクを実装・検証・文書まで終えたらコミットして push。持ち主が「実装はまだしない」と言う間は TASKS.md だけをコミット。外向きで取り消しにくい操作（リポジトリ名の変更、公開 gist の作成など）は実行の前に持ち主に確認する。

### 持ち主の指示（エージェントの記憶から移した、T139）

エージェントの記憶は開発機にしか無く、機械を移ると無くなる（T139）。**記憶に頼らない**: 会話で持ち主から受けた決まりはここに、決定・実測・落とし穴はこのファイルの各節に、タスクの状態は TASKS.md に書く。終わった時限の決まり（2026-11-05〜11-06 の並行の回）・置き換えられた項（T188）・経緯と持ち主の言葉の全文は [docs/notes/owner-instructions-history.md](docs/notes/owner-instructions-history.md)。

- **持ち主とは日本語で話す**。訪問者に見える日本語は、ふだんの言葉で（技術者の略語を避ける。「Python が層を順に呼び」は却下、「処理は Python で書かれており」は採用）、飾りの形容詞を足さず、読点は 1 文に 1 つ程度。文面は実装の前に見せる。**返事は短く、日本語で、読点は少なめ**。持ち主の手を借りること（端末での確認、文面の選択）は最後にまとめる。
- **言葉**: T93 のソフトウェアの Worker は「**ソフトウェアスレッド**」と呼ぶ（「助手」は論理コアと取り違えられた）。「4 本」は取りまとめ役 + ソフトウェアスレッド 3 本で、ハードウェアは「論理コア」。予備の道は「**フォールバック**」と書く。タスクの中の 1 つずつは「**子タスク**」（T359 はタスク、T359.6 は子タスク。英語では task・subtask）。**「歩」を使わない**（2026-10-16、持ち主「歩じゃ通じないからね？」）: 1 トークンを書く 1 回は「（答えの）ステップ」、プロンプトをまとめて読む所は「プロンプトのブロック」。
- **速さよりきれいなコード**: 少し遅くてもコードをきれいに保ち、きれいな形の中から速いものを選ぶ。効かなかった最適化は外す。残る小さな遅れは隠さず書く。**速くなるなら、差が小さくても原則として入れる**（2026-09-27、持ち主「小さい値でも速くなったら原則的に入れよう」: どの端末でも遅くならず正しさが保てれば）。止めるのは、コードがとても複雑になるときだけ。
- **分けたことで付く多少の遅れは受け入れる。大事なのはメンテナンスできること**（2026-10-11、持ち主「分割してるんだから多少は遅くなっても普通でしょって言ってんの。メンテナンスできるようにしたいわけ」。読み込みと変換にも、推論にも当てる）: 部品に分ける・状態に持ち主を置く・型を付ける回は、形のよさ（単独に試験できる、足す物が自分のファイルで済む）で決める。速さは 1 回測って数字を報告と台帳に書くが、**1〜2% ほどの差や、対照の幅と重なる差のために、測り直し・原因探し・形の作り直しをしない**（「1〜2%」は取りまとめ役の読みで、持ち主の言葉は「多少」）。はっきり大きく遅くなったとき（対照の幅のずっと外）は、数字を持ち主に見せて決めてもらう（止まって待たずに先へ進む）。速くするためだけのタスク（カーネル、シェーダ）の決まりは変わらない。
- **開発機の値を既定にしない**: スレッドの本数などは端末ごとに実行時に測って選ぶ（forward.js の検索）。開発機の数字は AGENTS.md に計測として書くだけ。
- **子タスク・孫タスク**: 1 つずつ CI・レビュー・デプロイする単位に `T番号.子タスクの番号` を付け、状態を子タスクごとに書く（TASKS.md のタスクの頭の「子タスクの番号」）。子タスクの中に 1 つずつ確かめて本線に入れられる単位が 2 つ以上あれば孫タスク `T番号.子.孫`（例は T397.1.2）。それより深くは分けない（要るなら持ち主に聞く）。1 回のデプロイにまとめることに意味があるもの（T369）は分けない。**分けるかどうかは持ち主を待たずに決める**（取りかかる時に自分で決めて台帳に書き、後の報告で伝える）。**子タスクが 1 つしか無いなら子の番号を採らない**。**調べで出た案は、調べの子タスクにしない**（作るものが別なら自分の番号）。孫タスクも、状態・コミットの件名・ブランチは自分の番号で。設計のタスクは、出した案が次のタスクの子タスクを決める。
- **番号は `T番号`・`T番号.子`・`T番号.子.孫` と書く**（2026-11-05、T646）。**数字と点のほかの字を使わない**（2026-10-10、持ち主「なんで勝手に数字以外を使ったの？」）。台帳・コミットの件名・ブランチ名（`t646-…`）・コメント・`tasks/T番号.md` のどれも。T646 で全部の番号を書き直し、T647 で履歴を書き換えた（古い SHA と新しい SHA の対応は `docs/notes/t647-commit-map-2026-11-05.txt`）。数字の T でない語（モデルの家族の T5、NVIDIA の T4、古い記録の中の検査の札 `T1`〜`T3`）は番号ではない。
- **前にやるべきことは採番する**: あるタスクの前に要る仕事は、それぞれ T 番号を付けて台帳に書き、取りかかる順を台帳の頭に書く（寄せ集めのタスクにしない）。
- **ブランチで試さず、出して戻す**: 本番の前にブランチで試す形はとらない（持ち主はブランチをスマホで試せない）。危ない変更は URL の旗（`?offline=on` など）の後ろに置いて本線に入れ、デプロイして `models.yml` で本番を確かめ、持ち主の端末で問題が出たら戻す。戻しが 1 つで済むようにコミットはタスクごと。**例外は見た目**（`preview.yml` はブランチを撮る）。
- **統合したブランチは消す**: 本線に入れたら、リモートとローカルのブランチを消す（`git push origin --delete <branch>`、`git branch -D <branch>`）。
- **持ち主が決めたら、蒸し返さずにすぐ従う**。ただし取り消しやすくしておく（決めるのは持ち主で、数字は材料として出す）。意見を聞かれたら先に考えを出し、持ち主が「実装はまだしない」と言う間は台帳だけを直す。
- **見た目の禁則（行頭の記号など）は考えなくてよい**（2026-11-26、持ち主「禁則は難しいので考えなくていい」: T372 の種のボタンが、スマホ幅で「·」で始まる行に出る件）。撮った見た目のまま入れる。
- **設定を黙って読まない・断る所は、追加で実装して読めるようにし、出どころを抽象化する**（2026-11-26、持ち主「追加実装して対応しない？抽象化してほしい」: T454 の float32 の `rope_scaling`）。取りまとめ役の読み: 断る・無視するより、読めるようにする側に倒す。
- **直列に戻す**（2026-11-06 の夕方、持ち主「減りが速いので直列にしてね」: 使える量の減りが速い）: 「役割と進め方」の (3) のとおりタスクを 1 つずつ（実装 → 確かめ → レビュー → 本線 → デプロイ → 次）。実装とレビューの担当を同時に何本も起こさない。走っている CI は待ってよい。ブランチ名の変更のように、ブランチが 1 本でないと事故る操作の前には、ほかの作業を全部本線に入れてブランチを消す。
- **a1-free ではメモリを遠慮せずに使う**（2026-09-26、持ち主「メモリたくさんあるから活用せよ」）: 重いものも、見込みの峰が `free -m` の available に収まれば回す（速さを測るものだけは、ほかが CPU を使っていないときに）。
- **`/benchmark/` の文面は詳しい説明でよい**（2026-09-27）: 訪問者向けのモデルのページと違い、計測のページは何を測ったか・どう読むかを省かずに書く。言い切れないことは言い切らない（T173 の案 A）。
- **最適にする的は持ち主の Android**（2026-09-27、持ち主「さっきの Android で最適になるようなのがいいな、わたしの端末だ」）: Xiaomi 13T Pro（Chrome、Arm Valhall の GPU、8 論理コア）。端末で測って選ぶ仕組み（T148 など）はそのままにし、決めごとで迷ったらこの端末で速いほうを取る。この端末の数字は /benchmark/ の報告（TASKS.md の T190・T191）。
- **タスクの見出しは `### T番号 [種類][分野] 題`**（2026-09-28）。分野は WebGPU・CPU・計測実行（ベンチ）・変換（取得と変換と GGUF）・解析分割（トークナイザ）・遠隔試験（CI）・文書・モデル・Bonsai・MLX（MLX の形で配られるモデルを動かす仕事）・Gemma4・Neohorse・Agents A1・Spark X・Saluki（その系統のモデルを動かす仕事）・その他（1 件しかない分野）。新しいタスクもこのどれかを付け、合わなければ持ち主に聞く。1 つの見出しに分野を 2 つ付けてよい（T232 の [Bonsai][WebGPU]）。
- **llama.cpp の中身はなるべく Python に取り込み、速さに関わる所だけカーネルに。使えるモデルが狭まるなら TypeScript で妥協する**（2026-10-13）: 読み方・変換・トークナイザ・書式・標本抽出の決まり・モデルの形は Python で書く（形と式を取る。行は写さない）。速さに関わる計算は自前の wasm のカーネル。**層を回す所を Python に戻すと 1 コア・4 GB までのモデルに限られる**（Pyodide の中のメモリはスレッドで分け合えず 32 ビット）ので、そこは今の TypeScript の forward のままでよい。llama.cpp そのものを wasm にして呼ぶ形は取らない（T504 の読み）。
- **なるべく Python、次に TypeScript。JavaScript はなるべく使わない**（2026-10-31、持ち主「JavaScript なくしてなるべく Python にするんだよ」）: (1) **これから書く試験と道具は Python を本体に**し、ブラウザか Node で走らせるしかない所（製品の JavaScript を走らせる台、Pyodide を呼ぶ橋）は **TypeScript（`.ts`）** で書く。`.mjs` で新しく書かない（Node 24 も bun も `.ts` をそのまま走らせる: 消すだけの構文で、`enum` などは書かない）。例: 計算は `tests/gpu_answers.py`、橋は `tests/fakes/gpu-answers.ts`。(2) **製品も、使えるモデルを狭めずに Python に移せる所は移す**（調べは T628）。製品の `src/` はもう TypeScript（T480）で、`.js` は `public/coi.js` だけ（束ねない Service Worker: `// @ts-check` のまま）。(3) **Python に移さないのは、移すとモデルが狭まる所と、ブラウザでしか動かない所**: 1 トークンの forward（層の輪とスレッド）、WebGPU の Worker とシェーダ、ページの画面と Worker の始まり、wasm のカーネル（AssemblyScript）。迷ったら、狭まるかどうかを測ってから決める。
- **文面と方針の判断は最後にまとめて、途中で要る判断は選ばせる**（2026-10-13）: 訪問者に見える文面と、急がない方針の判断は TASKS.md に積んで、作業の区切りにまとめて 1 回で出す。作業を先へ進めるのに要る判断は、選択肢（2〜4 個、勧めを先頭に、それぞれ何が起きるかを 1 行）で持ち主に選んでもらう。答えを待つ間は、その判断に依らない所を進める。
- **重要な質問のほかは、聞かずに自動で進める**（2026-10-15、持ち主「重要な質問以外は自動で進めてほしいなあ」。上の行をこれで絞る）。**取りまとめ役の読み**: 勧めの案があり、取り消しやすく、訪問者への害が小さい判断（実装の形、試験の線、置き場、今ある文の使い回し、勧めのある小さな文面の追加、標本抽出の既定、子タスクの順など）は、勧めの案で進めて TASKS.md に「取りまとめ役の決め（訳）」と書き、区切りのまとめで一覧にして見せる。**聞くのは重要なものだけ**: 取り消しにくい・外向きの操作、ライセンスと法の話、方針の番号（方針 1〜10）に触る決め、訪問者に大きな費用か害が出る決め（取得やメモリが大きく増える、既定のモデルが変わる、今あるモデルの答えが変わる）、勧めの案が立てられないもの。迷ったら進めて、まとめで見せる側に倒す。
- **不明点が無ければ、タスクが尽きるまで続けて作業する**（2026-10-24、持ち主「不明点がなければタスクが尽きるまで作業する、また、これを基本的なルールとして追記」）。1 つのタスクを本線に入れてデプロイしたら、報告して止まらずに台帳の頭の順で次に取りかかる。止まるのは、上の行の「重要な質問」に当たるとき・台帳に積んだタスクが尽きたときだけ。区切りの報告は短く書いてそのまま続ける。
- **タスクがなくなるまで、止まらずに次のタスクに着手し続ける**（2026-11-12、持ち主「無限にタスクがなくなるまでタスクに着手するようにしてね」「タスクなくなったの？」: 取りまとめ役が列を絞りすぎて、手が空いているのに次を起こさなかった）。列が 1 つ空いたら、その応答の中で台帳から次を起こす。台帳の頭の順が待ちで詰まったら（前のタスクと同じ所に触る・CI を待っている）、その下の未着手・進行中の残りから、いま起こせるものを探して起こす。持ち主の判断が要るタスクは飛ばして区切りのまとめに積み、それで止まらない。「いま起こせるものが無い」と言うのは、台帳の未着手と進行中を全部見て、どれも判断待ちか走っているタスクとぶつかると確かめた後だけ。
- **並べるのは、安全に並べられるタスクだけ**（2026-11-12、持ち主「安全に並列に進められるタスクだけ並列に進める」「レビューが詰まってるあいだ、安全だから並列数増やせそうな気がするけど、無理なの?無理はしなくていい」。下の「直列に戻す」をこれで緩める）: 触るファイルと表が重ならないタスクを、担当ごとに別のワークツリーで。同じ表に行を足すタスク（家族と家族、一覧と一覧）は前のものが本線に入ってから。レビューは実装の列と並べてよい。本数は開発機の CPU（2 コア）とメモリで決める（取りまとめ役の読み: CI の待ちが中心の担当は数えず、手元で重い試験を回す担当は 2〜3 本まで）。使える量の減りが速いと持ち主が言ったら直列に戻す。**2026-11-12 の夜に直列に戻した**（持ち主「上限が心配だから順次、直列にしよう」: 並べて 8 本まで増やした後）。2026-11-26 の夜に持ち主がまた並べてよいと言った（「安全な本数まで並列数あげていい」）: いまは触るファイルの重ならないタスクを 3 本まで（取りまとめ役の読み: 開発機 2 コアで、手元で重い試験を回す担当を数える）。戻すときは、走っている担当のうち始めたばかりのものを止め（後で続きから起こせる）、深く進んだものは終わらせてから 1 本にする。
- **「次に取りかかる」と書いたら、同じ応答の中で次を起こす**（2026-11-06、持ち主「なんで取り掛からなかったの？」）: 区切りの報告は、次の担当を起こす呼び出しか CI の待ちと同じ応答で出す。起こすものが無い（台帳が尽きた・持ち主の答えを待つ）ときだけ、そう書いて止まる。
- **手元の道具は bun でも回す。CI とデプロイは Node 24 のまま**（2026-10-25、方針 3 は変えない）。軽い組は `RUNTIME=bun … bash tests/suite.sh light`（bun で回せない試験は `suite.sh` の `BUN_LEAVES` が訳つきで外す）。道具を書くときは両方で走る形に: `node:module` の `stripTypeScriptTypes` は `tests/untyped.ts` の `blanked()` で、部品をまっさらに読み直すのは `tests/fresh.ts` で（bun は `file:` の URL の問いを落として同じモジュールを返すので、bun では絶対の道に問いを付ける）、`readdirSync` の順に頼らない、`process.execPath --check` を使わない。**bun の未対応を見つけたら上流（oven-sh/bun）に PR を出すのが目標**: 置き場は `~/GitHub/bun`（`origin` が上流、`my` がフォーク）。**手元では建てない**（bun のビルドは clang と rustc の LLVM の大きい版が同じであることを求め、手元の Rust は LLVM 23）。PR は再現と issue の文から。違いの一覧と建て方は docs/notes/t584-bun-2026-10-25.md、上流に出す候補は TASKS.md の T585。
- **持ち主の端末での計測は、実装が全部終わってからまとめて 1 回**（2026-10-01、持ち主「…そんなに何回も計測頼めないよ？」）。タスクごとに「この端末で押してください」と頼まない。端末でしか分からないことは TASKS.md の「持ち主の端末でまとめて見るもの」の 1 つの一覧に積み、実装は端末の数字を待たずに先へ進む（CI と式で決められる所まで決め、覆す条件を書く）。一覧を頼むのは、並んでいる実装が本線に入り終わったときに、端末ごとに 1 回で済む手順にまとめて。端末ごとの手順は [docs/notes/owner-devices-2026-11-21.md](docs/notes/owner-devices-2026-11-21.md)（T311: 開く URL・押すもの・写すものと、一覧の項目との対応表）: 一覧に項目を足したら、その手順と対応表にも足す。
- **手元でやることと CI でやること（2026-10-09）。手元で軽く確かめてから CI に出す。**
  - **手元でやる**: 編集、`node --check`・`bash -n`、pytest（`.venv`）、smoke、`npm run build`、作り物と小さいモデルの試験（forward-check・threads-check・worker の試験・守りの網など）。**ページや Worker を変えたら、実ブラウザで通しで見る**: ビルドしたページを Playwright の Chromium（`tests/e2e.ts`）か **Chrome DevTools MCP**（持ち主「Chrome DevTools MCP も活用してね」）で開き、準備完了・答え・止めるボタン・設定・モデルの切り替え・コンソールのエラーを見る。見た目は前後の画面を撮って比べる。モデルはサイトの小さいもの（stories260K・tiny-lm・llm-jp-3 150M まで）で、先に `free -m` を見る。
  - **CI だけ**: WebGPU（lavapipe・SwiftShader・Dawn を手元で回さない）、GB 級のモデル、Firefox と WebKit、速さの判断（手元の数字で決めない）、全部の組。
  - **サブエージェントへの頼みには、この 2 つをここから写す**（記憶から書かない: 2026-10-09 に要約から「手元にブラウザは無い」と書き、頼み 8 本に写し続けた）。頼みに書く決まりは、ほかも AGENTS.md の文から写す: 待ち方（run の ID と期限、`pgrep -f`・`pkill -f` を使わない、`run_in_background` の中で `&` を使わない）、作業ファイルの置き場（リポジトリの `.tmp/`、`$HOME` と `/tmp` に置かない）、本線に触らないこと。
- **WebGPU の試験は CI で回し、ログから読む**（2026-09-27、持ち主「…必要な情報は CI で細かいログ出してそっちから解析しない？」）。開発機（a1-free、ARM の 2 コア）で lavapipe・SwiftShader・Dawn の gpu-check や bench-check の GPU の節、実物のモデルの GPU の確かめを回さない。WebGPU の確かめはブランチを push して `gpu-prompt.yml`（Dawn と SwiftShader）・`bench.yml`・`preview.yml` を CI で回し、判断に要る細かい数字（層ごとの誤差、形ごとの線と比、段ごとの秒）を CI のログに出して、そこから読む。
- **`$HOME` に黙ってファイルを作らない**（2026-09-26、持ち主「$HOME には無言でファイル作らんでほしいなあ」）。作業ファイルはリポジトリの中の `.tmp/`、venv は `.venv/`（どちらも `.gitignore` にある）。pytest の `tmp_path` も `.tmp/` に（`tests/conftest.py` が `PYTEST_DEBUG_TEMPROOT` を向ける）。`$HOME` の下に何か要るとき（道具が入れるキャッシュなど）は先に言う。`~/tmp` は持ち主がほかでも使うので、使ったら自分の作ったものだけを消す。サブエージェントへの頼みにも書く。
- **失敗で持ち主に迷惑をかけたら**（2026-09-20、`/tmp` に大きいものを写して機械を落とした）、謝るのは 1 回、作業ツリーの状態を正確に伝え、続ける前に確認する。
- 「c,p」「c.p」はコミットして push の意味。作業ツリーに 2 つのタスクの変更が混ざったら、まとめてコミットせず、タスクごとの中身をステージしてから（例: そのタスクだけの版のファイルを作って `git add`）コミットする。

## プロジェクトの目的と方針

ブラウザ上の WebAssembly 版 Python（Pyodide）だけで言語モデルを動かす**実験**。実用のエンジンではなく、「WASM Python でどこまでできるか」を測って公開することに価値を置く。JavaScript + WASM 版は別プロジェクトで作る（ここではやらない）。

決定済みの方針（変えるときは持ち主に確認する）:

1. **バイナリをリポジトリに入れない。** モデルのダウンロード・変換・量子化・分割はすべてビルド時（`make models`）に行う。
2. **Pyodide は常に最新版**を実行時に解決して読み込む（`src/runtime/worker/pyodide.ts`）。手で上げるバージョン定数は置かない。CDN が落ちていたら動かなくてよい（信頼性のための仕組みは足さない）。Service Worker（`public/coi.js`）は COOP/COEP を足すために置き、登録に失敗しても 1 コアで動く（T93）。**オフラインでも使えるように、その Service Worker で Pyodide と NumPy の応答を保持する**（T111、既定。`?offline=off` で外せる。版が URL に入ったファイルは写しがあればネットに聞かない）。
3. **Node は 24 LTS**（`.nvmrc`）。ページは Astro、チャット風 UI。
4. **既定モデルは Shisa V2.1c LFM2 350M**（2026-10-15、持ち主が T511.5 の比べを見て決めた: 問いに答える小さいモデルのうち事実の当たりがいちばん多い。初めての訪問は 379 MB を Hugging Face から取って変換する。T511.6）。**置き場は `src/models/listed.ts` の `DEFAULT_MODEL` の 1 か所**（窓口 `src/models.ts` が出す。一覧に無い id なら読み込みの時に投げる）（ページの始まり・覚えたものも URL も無い訪問・保存の消えた大きいモデルの代わり・「Other repository…」から戻す値が読む。`models-check` が既定の id と 500 MB 以下を見る。e2e はモデル ID `default` で名指さない訪問を開く）。一覧の並び（T128）は変えず、tiny-lm は一覧の先頭のまま（イントロのボタンが選ぶ）。選んだモデルは次回も覚えている（`localStorage`。`?model=` などの URL が優先。HF から 500MB 超を取り直すモデルは無確認では始めない: 線は `src/models/memory.ts` の `UNASKED_BYTES`、聞くかは `asksBefore()` の 1 か所で、ページの選ぶ所・覚えたモデル・保存の確かめが読む。T643.6）。既定は llm-jp → tiny-lm → llm-jp → tiny-lm → Shisa と、質と軽さの間で変わってきた。**一覧の並び**: `MODELS` を作るときに並べ替えて決める（ファイルの中の順ではない）: 各グループの中は「日本語が使える（項目の `japanese`: note の「日本語」と食い違えば `models-check` が落とす）軽い → 重い、そのあと英語だけの軽い → 重い」（T128、大きさは `modelBytes()`。`tests/models-check.ts` が順を見る）。英語だけのモデルは、はじめは全部見せて、あとで減らす（持ち主の判断）。
5. 大きいモデルは **int8 で配布**し、量子化前の原本も選べるようにする。**int8 より小さい重みは品質が 3〜5% 落ちても採る**（T98。4 ビットは届かず 6 ビットに決まった。ただし**コードをきれいに保つことを速さより優先する**）。**既定値でモデルを手加減しない**（T56）: 生成の長さの既定はコンテキストいっぱい（`steps: 0`）、コンテキストはモデル本来の値（ページの上限 4096 まで）。**URL の `?context=N` はその上限を越えてよい訪問者の明示の頼み**（T281: HF から変換するモデルだけ。下の「HF からの取得と変換」の保存の名前の項）。
6. GitHub Pages（静的ホスティング、HTTP ヘッダ変更不可）で動くこと。**スレッドは Service Worker で取れたときだけ使い、取れない端末でも同じ速さの 1 コア版で動く**（T93）。**Safari で動かない機能も足してよい**（T101 の Memory64: 4GB を超えるモデルは Chrome と Firefox だけ）。
7. コミットは関心ごとに分け、英語の命令形の件名。main に push するとデプロイされる（2026-09-26 までの既定のブランチは master: T140）。
8. **ライセンスで一覧から外さない**（2026-09-25）。非商用のモデルも、原本がゲート付きのモデルの写しも入れる。ライセンス名はモデルカードから写す（`tests/models-check.ts` が見るのは、どの出どころにもライセンスがあることと、GGUF が原本と同じことだけで、カードの言葉とは比べない）。例外は持ち主が掛かるライセンスを選んだ所だけで、訳は `src/models/licenses.ts` のコメント（T302: GPT-2 124M は 4 つの大きさで同じ「Modified MIT License」、Hermes 3 は元の「Llama 3.2 Community License」。この 2 つは `models-check` が名前を固定している）。
9. **既定で GPU をなるべく使う**（2026-09-26）: WebGPU がある端末では、オプションなしで GPU を使う。端末ごとに測って、GPU が CPU より遅ければ自動で CPU に戻す。**オプションで出し入れする形にしない**。**測って選ぶのは重みを 2 重に持てるモデルだけで、2 重に入らない大きいモデルは読み込みの前に GPU だけと決め、CPU の側は `/benchmark/` の CPU の節の読みの速さから見積もる**（2026-09-27、T156 の案 B）。
10. **ライセンスは MPL-2.0**（2026-09-27、T174）。ほかのプロジェクトのコードを写すときは、そのファイルのコメントに元の著作権の行と許諾文の全文を残す。GPL などのコピーレフトの行は写さない（形だけを取る、T168 の clpeak）。

## 現在の構成

場所の決まり: Python のソースは `src/python/`、実行時の TypeScript（worker・forward・GPU・シェーダ・ベンチの Worker）は `src/runtime/`（束ねられる）、ページのスクリプトは `src/page/`・`src/benchmark/`、作る物（カーネルと Python の zip）は `src/runtime/built/`（`.gitignore`）、`public/` はそのまま配る物（`coi.js`・`coi-test/`・`models/`）だけ。窓口（`llama2_numpy.py`・`llama2_convert.py`・`worker.ts`・`forward.ts`・`shaders.ts`・`gpu.ts`・`benchmark/gpu.ts`・`src/models.ts`・`src/bench.ts`）は部品を読み込んで名前を出すだけで、中身は隣のフォルダにある。**道具は場所を書かず `tests/tree.ts`・`tests/tree.py` に聞く**。

### 製品

1 行 1 つの役割。部品の一覧と中身の細部は [docs/notes/layout.md](docs/notes/layout.md)（表の全文）。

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
| `README.md` と `docs/` | 訪問者向け（英語）。日本語の内部の文書は `docs/notes/`、済んだタスクは `tasks/` |

### 試験と道具

**探し方**: 検査は `tests/` に、名前が中身を言う（`<部品>-check.ts`・`<部品>-parts-check.ts`・`<部品>-modules-check.ts`・`test_<部品>.py`）。軽い組と全部の組の中身は `tests/suite.sh` の `part` の行が一覧。ここには、知らないと使い方を誤るものだけを書く。検査ごとの細部は [docs/notes/tests-and-tools.md](docs/notes/tests-and-tools.md)（表の全文）。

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

## 設計の決まり（いまの形）

全文は [docs/agents/design.md](docs/agents/design.md) を参照。

- 物差し
- 守りの網と、「同じ」を言う道具
- 木と束
- 型
- 状態の持ち主
- Python のエンジンと変換器
- ページのエンジン（forward）
- シェーダと端末の鍵
- 失敗の運び方
- 試験の作り
- 計測の読み方

## 物を足す手順

どの手順も「触る所」と「忘れると誰が教えるか」まで書く。**教えないと書いてある所は、黙って別の動きになる**。試験の側の 2 つ目の写し（`FACTS`・`ORDER`・`KINDS` など）はわざと 2 回書いてあるもので、足したら一緒に直す。

各項の全文は `docs/notes/adding/` にある。**物を足す前に、その項の全文を読む**（ここは索引）。

### モデルを一覧に足す（`src/models/`）

一覧に項目を足す・書式や BOS を替えるとき。**`bos` と `template` は組**（片方だけだとエラーにならず文が悪くなる）、GGUF は先に `gguf_check.py tensors` を 1 つずつ、書式は `format_check.py` で本物と突き合わせ、書かせて人が読む。**項目の数（HF・GGUF・Q8_0）は README と `docs/architecture.md` の文にあり、`tests/docs-check.ts` が違えば落とす: 足したら直す**（T309）。全文は [docs/notes/adding/models-list.md](docs/notes/adding/models-list.md)。

### 家族（config.json の `model_type`）を足す（変換器）

変換器に新しい `model_type` を読ませるとき。`convert/families/` に `Family` を 1 つと `FAMILIES` に 1 行、試験は `test_families.py` の `FACTS` の 1 行。**`_replace` は GGUF の名前も引き継ぐ**。llama.cpp が値や並びを変えて書くテンソルは家族の `gguf_marks(config)` の表（印は `convert/gguf.py` の `MARKS`。名前を `endswith` で選ばない: 書き忘れるとエラーにならず値が違う）。**家族の `title` は訪問者に見える**（T309: `python_facts.py` の `families` が書き出し、ページの一覧の最後の項目 `OTHER_REPOSITORY`（`src/page/repository.ts`）が組む。README の `?hf=` の文は手で書き、`tests/docs-check.ts` が表と違えば落とす: 家族を足したら README にも。README と `docs/architecture.md` の一覧の項目の数（HF・GGUF・Q8_0）も同じ検査が見るので、項目を足したら数も）。全文は [docs/notes/adding/family.md](docs/notes/adding/family.md)。

### アーキテクチャを足す（`LAYOUTS`）

forward の計算が違うモデルのとき。`engine/layout.py` の `LAYOUTS` に `Layout` を 1 つ、JavaScript は `contracts/form.ts` の `Arch` の 1 か所（`forward/architectures.ts` は書き出し）。新しい事実は計画の鍵まで同じ名前で通す。全文は [docs/notes/adding/architecture.md](docs/notes/adding/architecture.md)。

### ファイルの形式を変える・行を足す

legacy 形式の行を足す・動かすとき。行は `layout.py` のそのレイアウトの関数だけで、**行を動かしたらファイルの形式の変更: `CONVERTER`**（入れ替えは `ORDER` と本物のファイルだけが落とす）。**層によって形の違う行は、形ごとに別の名前の束にする**（1 層だけの束は変換器が束と読まない）。設定は変換器から `footprint()` まで 1 つの辞書で渡る（`worker-sink-check`）。全文は [docs/notes/adding/file-format.md](docs/notes/adding/file-format.md)。

### 層の種類（状態を持つ層）を足す

LFM2 の畳み込みや Qwen3.5 の linear のような層のとき。Python は `Stateful` と `STATEFUL_LAYERS`、JavaScript は `forward/<種類>.ts` と `forward/kinds.ts` の表の**最後**に 1 行。状態を読んで書く段をスレッドに出すなら、読む置き場と書く置き場を分ける（`linear.ts` は層の数 + 1 の置き場を回す: T285）。全文は [docs/notes/adding/layer-kind.md](docs/notes/adding/layer-kind.md)。

### dtype（詰め方）を足す

ファイルの dtype を足すとき（塊の型は「GGUF の型」）。`engine/dtypes.py` の `DTYPES` に 1 行と `jobs.ts` の `PACKED` に 1 行、同じ見出しでほかの dtype と大きさが重ならないこと。全文は [docs/notes/adding/dtype.md](docs/notes/adding/dtype.md)。

### カーネル・仕事の種類を足す

wasm のカーネルと段の仕事のとき。静的データを置けない、relaxed SIMD は別ファイル、`WORK` の最後に 1 行、**`tests/kernels-in-browser.ts` に足す**、ctypes の署名は `kernel_signatures.py` が見る。**塊の型（`BLOCKS`）を足すなら、型の番号で分ける並びが 4 か所（`rowsOf`・`tileOf`・`matmul_sbw_tile`・`sb_row`）で、1 行忘れるとその型は何も書かない**（`blocks-check` が落とす）。全文は [docs/notes/adding/kernel.md](docs/notes/adding/kernel.md)。

### GGUF の型・取り込み元の種類・トークナイザの候補を足す

GGUF の型・段取りの取り込み元・置き場・トークナイザの候補・語彙の読み手・量子化の札のとき。読み手は変換器の側に置く、同じ番号で塊の大きさが 2 通りある型は読まない、元の実装から写したら許諾文の全文。トークナイザの候補を足すと、ページの `folder.ts` の `TOKENIZERS`（`python_facts.py` が書き出す）の門の文が名前から組まれて変わる: **訪問者に見える文なので持ち主に見せてから**。全文は [docs/notes/adding/gguf-sources-tokenizers.md](docs/notes/adding/gguf-sources-tokenizers.md)。

### 標本抽出の規則を足す

`Sampling` の欄を足すとき。**既定は「その規則なし」**、kernel・NumPy・`likecpu.ts` の 3 つは同じ形、GPU の SAMPLE に足さない限りその設定の生成は CPU。全文は [docs/notes/adding/sampling.md](docs/notes/adding/sampling.md)。

### エンジンのシェーダを足す・ステップの行列に詰め方を足す

WGSL を足すとき。目録 `shaders/engine.ts` に行（どこに足しても鍵は 1 回変わる）、作る関数の局所の名前はほかの部品の最上位の名前と違うものに。確かめは CI。全文は [docs/notes/adding/shaders.md](docs/notes/adding/shaders.md)。

### worker の知らせ・計画の鍵・GPU の計画の鍵を足す

知らせ・計画の鍵のとき。型は `contracts/` の 1 か所、ページは `receiver.ts` の `HEARD` に 1 行と `heard.ts` の `ENDS`（含む一覧）、worker は `REPLIES` に 1 行。全文は [docs/notes/adding/messages-plan-keys.md](docs/notes/adding/messages-plan-keys.md)。

### 失敗の種類・GPU の訳・黙った catch・後から取るファイル

失敗の種類は `KINDS`（`refused` になりうる `new Failure(` は `again` を書く）、GPU の訳は `REASONS`（文面は持ち主）、黙った catch は `silent-check`、後から取るファイルは `LATER`。全文は [docs/notes/adding/failures.md](docs/notes/adding/failures.md)。

### 実行時のファイル・Python の部品・ページの部品を足す

部品を足すとき。ページの URL の名前は `parameters.ts` の `NAMES`、ページの保存は `remembered.ts` の `recall`・`keep` だけ、Python を変えたら `make python`。全文は [docs/notes/adding/runtime-python-page-parts.md](docs/notes/adding/runtime-python-page-parts.md)。

### 試験の作り物・偽物・道具を足す

作り物は `tests/made_up.py` から（**値の決め方に手を入れると全部の作り物が変わる**: 新しい関数に）、偽物は `tests/fakes/`、作業のフォルダは `scratch()`、取得は `tests/fetching.*`。全文は [docs/notes/adding/test-fixtures.md](docs/notes/adding/test-fixtures.md)。

## これまでに分かったこと（決定・実測・理由）

全文は [docs/agents/findings.md](docs/agents/findings.md) を参照。

- 土台
- HF からの取得と変換
- トークナイザ
- スレッドとメモリ
- CPU のカーネル
- WebGPU
- `/benchmark/`
- 足したモデルと、そのとき分かったこと

## 落とし穴（実際に踏んだもの）

全文は [docs/agents/pitfalls.md](docs/agents/pitfalls.md) を参照。

- ページとブラウザ
- Service Worker・隔離・回線
- メモリ・Worker・保存
- Python・Pyodide・トークナイザ・変換
- カーネルと正しさの試験
- WebGPU
- CI・道具・git
- 計測とモデルの質

## 検証手順

1. エンジン・`quantize.py` を変えたら、まず `.venv/bin/python -m pytest tests -q`（リポジトリの中の venv、docs/notes/dev-setup.md。system の python3 では tokenizers が無く、本物の tokenizers と比べる試験が skip になる）と `node tests/smoke.ts`（どちらもデプロイでも走る）。加えてネイティブの Python で回帰確認する: stories15M（float32）で `Once upon a time` の greedy 出力が `Once upon a time, there was a little girl named Lily. She loved to play outside in the sunshine.` で始まること。stories260K なら `...She loved to play outside in the park.`。余裕があれば llama2.c の `run.c` を `gcc -O2` でビルドして全文一致を見る。
2. ページや Worker を変えたら、**実ブラウザで通しで確認する**: `npm run build && node tests/e2e.ts [モデル ID] [chromium|firefox]`（準備はスクリプト冒頭のコメントと docs/notes/dev-setup.md）。「Run が有効になる → Enter → 回答の下に tok/s が出る」まで待ち、スマホ幅でページ自体がスクロールしないことと、決定的なモデルでは出力の冒頭も確かめる。
3. push 後は `node tests/ci.ts deploy` でデプロイを待ち（終わり方 5 は公開された: Pages の段が落ちて `again` が起こした run が通った。そのまま本番の確認に進み、表の 1 行目の run の `deploy` のジョブの「The run's artifacts」の一覧と「Found N」を台帳の T677 に足す。1 回の 5 で `deploy.yml` を直さない。`again` の起こした run が見つからず main のいちばん新しいデプロイに落ちたときも 5 と表の「again: success (run X)」になる（ログの「no dispatch of its minutes appeared」の行で分かる: そのときは run X が落ちた commit を含むかを見る）。T679 のレビュー）、本番に対して同じ確認をする: `node tests/e2e.ts stories260K chromium https://takano32.github.io/pyodide-llm/`。
4. **WebGPU（`src/runtime/gpu.ts`・`gpu/`・`shaders.ts`・`shaders/`・forward の GPU の道）を変えたら、ブランチを push して CI で**（開発機では回さない）。**既定は軽い組なので、判断の前は `full=true` で**: `node tests/ci.ts run gpu-prompt.yml [full=true] [models="synthetic tiny-lm"] [real="hf-qwen2.5-0.5b-instruct hf-qwen3-0.6b"] [forms=TF.js] --ref <ブランチ>` を裏で。読むのは各回の「keys and values … — FAILED」の有無、層ごとの表（NumPy と E16）、`- A: … of the line`、`seconds of`。**実物（`real=`）は `engines=dawn` で Dawn のジョブだけを回す**（SwiftShader のジョブは 1B 級の実物で 90 分の期限まで走る。SwiftShader で回すなら `forms=` を付ける: 360M 以上は形を選ぶ計測が 180 秒を越える）。
5. **カーネル（`kernels/*.ts`）か、それを呼ぶ `forward.ts`・`jobs.ts` の道を変えたら、ブラウザのエンジンでも**（Node の試験は V8 の最初の段だけを見る）: `node tests/ci.ts run tests.yml only_extra=true extra="pip install numpy && npm ci && make kernels && npx playwright-core install --with-deps webkit && node tests/kernels-in-browser.ts webkit" --ref <ブランチ>`（`only_extra` は NumPy を入れないので `pip install numpy` が要る: `make kernels` の `python_facts.py` が読む。T668。Chromium と Firefox は `chromium firefox`、arm64 は `runner=ubuntu-24.04-arm`、macOS は `runner=macos-latest`）。**CPU はランナーしだい**（WebKit の x86-64 の誤りは AMD の EPYC に当たった回で出た）。新しいカーネルは `tests/kernels-in-browser.ts` に足す。
6. **27B と Saluki の計算が変わりうる変更**（行列積・回した基底・3 値と塊のカーネル・linear の層・GGUF の読み・一覧の項目・`footprint()`・**GPU に置く門**（T588: T271.1 が門を外して `dry` の GPU の期待が 1 日落ちた））は、ブランチを push して `tests/page_27b.sh`・`tests/page_saluki.sh` を CI で（頼んだときだけ。参照を前の run から `REFERENCES=<run の ID>` で取ると短い）。**先に `STAGES=dry`** が通ること。長い走りは短い走りで道具を先に通す。数が動いたら、線でなく原因を見る（符号 1 つの誤りは丸めの下で見えない）。
7. **変換器の出すもの（options・tokenizer.bin）か、一覧の項目の `bos`・書式・`specials` を変えたら**: `.venv/bin/python tests/conversions_compare.py <取得のフォルダ>` で一覧の全項目の前後（変わった鍵、tokenizer.bin、一覧として・`?hf=` として送る ID）を出して、変わった項目を 1 つずつ読む。それから `tests/format_check.py <同じフォルダ>` と `--hf`。書式の読み手に触ったら `tests/template_corpus.py`。どれも手元の `.venv` で回る（全項目で約 10 分ずつ）。**加えて CI で、実物の小さいモデルを transformers と比べる参照を 1 本**: `node tests/ci.ts run tests.yml extra="bash tests/reference_qwen35.sh --only=real" --ref <ブランチ>`（Qwen3.5 0.8B、約 4 分。T424: 頼んだときだけ回す道具は、T369 の回に変換器の `bos` が変わって本線で落ちたまま気づかれなかった）。
