# 技術的負債解消レポート・性能改善総括（T2997）

初回コミット（`48de087b` / `2023-11-02`）から現在（`5849f7ec` / `2026-12-13`・累計 **6,344 コミット**）に至るまでのコードベース規模、技術的負債の解消実績、実機ベンチマーク・CI 性能改善、および残存する定量的課題を実測値に基づき総括する。

---

## 1. リポジトリ規模と構成（`5849f7ec` 時点実測）

| 領域 | ファイル数 | 総行数 | 備考 |
|---|---:|---:|---|
| `src/python/`（`.py`） | 159 | 53,126 | エンジン（`engine/` 100 本）・変換器（`convert/` 59 本） |
| `src/runtime/`（`.ts` + `.wgsl`） | 195 | 44,003 | `.ts` 170 本（42,669 行）+ `shaders/wgsl/` 25 本（1,334 行） |
| `src/page/`（`.ts` / `.tsx`） | 85 | 25,502 | Vite エントリ + 遅延読み込みパネル群（`T1011`〜`T1018`） |
| `kernels/`（`.ts`） | 31 | 3,907 | AssemblyScript WASM SIMD / relaxed SIMD / Memory64 カーネル |
| `scripts/`（`.py` / `.ts`） | 33 | 9,414 | 変換・量子化・アーカイブ・CI 検証スクリプト |
| `tests/`（`.py` / `.ts` / `.sh`） | 1,615 | 302,098 | 単体・契約・ブラウザ・GPU・回帰テスト群 |
| `.github/workflows/`（`.yml`） | 15 | 2,585 | CI / Pages デプロイ / 定期検証ワークフロー |
| `catalog/models.json` | 237 モデル | — | HF リモート 225 件（うち GGUF 203 件）・66 家族定義 |

---

## 2. 技術的負債の解消実績

### TypeScript 厳格化・型安全契約（`node tests/types.ts` 実測）
- **完全 TypeScript 化**: `src/` 配下の `.js` は `T480` でゼロ化済み（非バンドルの `public/coi.js` のみ `// @ts-check`）。
- **型チェック 4 プロジェクト全通過**: `tsconfig.page.json`（0.9 s）・`tsconfig.worker.json`（1.1 s）・`tsconfig.sw.json`（0.1 s）・`tsconfig.tests.json`（2.7 s）。
- **`any` / 抑制コメント完全ゼロ**: 対象 **309 本** の TypeScript ソース全体で `any` **0 件**、`@ts-ignore` / `@ts-expect-error` **0 件**。
- **危険な型回避の上限管理**: 非 null 表明 `!` は **7 件**（上限 `SURE_MOST=8` 未満）、型キャストは **21 件**。
- **暗黙グローバル統制**: `src/runtime/` 配下 181 ファイルが参照するアンビエント識別子は `tests/types.ts` の `AMBIENT` 59 件と完全 1 対 1 一致（未使用 0 件・未登録 0 件）。

### 境界整理・契約テスト整備
- **Python / TypeScript・WASM・WGSL 3 層境界の明文化**（`T966.1` / `T1415`）: `docs/notes/python-ts-boundary.md` に責務と撤去基準を固定。
- **URL パラメータ / Storage 窓口の一本化**（`T643.3` / `T643.9`）: `src/page/parameters.ts`・`src/page/remembered.ts` に集約し、`tests/contracts/page-parts-check.ts` と `tests/checks/silent-check.ts` で逸脱を機械検出。
- **ドキュメント・CI 同期監査の自動化**: `tests/checks/docs-check.ts`、`tests/unit/test_browser_matrix_t2694.py`（`docs/notes/browser-test-matrix.md`）、`tests/unit/test_ci_playbook_t2696.py`（`docs/notes/ci-workflows-playbook.md`）、`scripts/quantize.py --bench-ppl`（`T1146`、1 秒未満の PPL 劣化ゲート）を導入。
- **初期バンドル分割**（`T1011` / `T1014` / `T1015` / `T1018`）: `src/page/main.ts` から履歴ドロワー・設定管理パネル・RAG パネルを動的 `import()` へ分離。

---

## 3. 性能改善総括

### 実機推論ベンチマーク推移（iPhone Safari / iOS 18.7 / Apple GPU 4c）
`docs/notes/benchmarks/2026-12-03-iphone-safari.md`（`aa53b74`）と `docs/notes/benchmarks/2026-12-10-iphone-safari.md`（`9edd852`・`?run=quick`）の Llama 3.2 1B 幅実測比較:

| 指標 | 2026-12-03 (`aa53b74`) | 2026-12-10 (`9edd852`) | 改善率・所見 |
|---|---:|---:|---|
| CPU 1 スレッド decode（int8, 211 MB/tok） | 79.4 tok/s（12.6 ms, 16.7 GB/s） | **119.3 tok/s**（8.4 ms, 25.1 GB/s） | **+50% 向上** |
| CPU 4 スレッド decode（int8, 211 MB/tok） | 80.8 tok/s（12.4 ms, 17.0 GB/s） | **125.9 tok/s**（7.9 ms, 26.5 GB/s） | **+56% 向上**（帯域天井 32.8 GB/s の 81%） |
| CPU 4 スレッド 16-tok prefill | 6.00 ms/tok（20.3 G MAC/s） | **2.45 ms/tok**（49.6 G MAC/s） | **2.45× 高速化** |
| CPU 3 値 `matmul_t2`（1 スレッド） | 実行エラー（`plain.matmul_t2` 未定義） | **0.518 ms**（int8 比 1.2×） | `T817` で修正・完走確認 |
| GPU 1 層 decode（`DP4A, fused, flash_attn_vec`, 68.4 MB） | 4.50 ms（15.2 GB/s, 16 層 72.0 ms） | **3.19 ms**（21.4 GB/s, 16 層 51.1 ms） | **+41% 高速化**（16 層換算 19.6 tok/s・`llama.cpp` 分割比 2.86×） |
| GPU 16-tok prefill（`batched (T135)`） | 4.10 ms/tok（59 GFLOPS） | **3.45 ms/tok**（71 GFLOPS） | GPU も +19% 向上（ただし CPU が 2.45× 化し CPU 優位） |
| Next-gen GPU ÷ CPU（初回計測） | 未計測 | `MXFP4` **1.71×** / `Ergo MoE` **1.30×** / `Sparse Attn` 0.10× / `ViT` 0.50× | `T908` 経路選択の根拠データを確定 |

- **モバイル安定化**: `T907` により低 `maxBufferSize`（iPhone 683 MiB）や `deviceMemory` 非公開時の過大バッファ確保を回避し、WebKit Jetsam によるタブ強制リロードを防止。
- **見送り判断の定量化（`T876.2`）**: 実測の dispatch 増分（`+2` dispatch で `+0.03 ms`）・Bridge 往復（`615.1 µs`）・ユニファイドメモリ帯域に基づき、費用対効果の低い 4 件（`T551` / `T566` / `T578` / `T579.2`）を明確に見送り確定。

### CI ワークフロー性能改善（`docs/notes/ci-optimization-t918.md`）
- `.github/actions/setup` の統合（`cache: pip` / `cache: npm`）と `kernels-*` / `models-v3-*` クロスワークフローキャッシュ共有、および `15/15` 全ワークフローへの `GITHUB_STEP_SUMMARY` 計測表導入を実施。
- Warm cache 目標ベースライン: `deploy.yml`（build）`240–300 s → 120–160 s`（約 40–50% 短縮）、`tests.yml`（light）`240–300 s → 130–180 s`、`preview.yml` `360–480 s → 270–360 s`。

---

## 4. 残存する定量的課題（次の改善ターゲット）

1. **Python アーカイブのバイト予算超過**（`python3 scripts/python_archive.py --audit` 実測）:
   - `engine.zip`: **448,446 B** / 予算 420,000 B（+28,446 B 超過、100 ファイル・docstring 比率 10.9%）
   - `converter.zip`: **258,287 B** / 予算 240,000 B（+18,287 B 超過、59 ファイル・docstring 比率 13.6%）
   - 5 分割 `core.zip`: **369,530 B** / 予算 360,000 B（+9,530 B 超過、81 ファイル・docstring 比率 11.7%）
   - 一方で `gpu.zip`（15,495 / 32,000 B）・`benchmark.zip`（5,057 / 16,000 B）・`ui.zip`（58,430 / 72,000 B）は予算内に収まっている。遅延分割または予算基準の棚卸しが必要。
2. **TypeScript `!` 上限の引き締め**: `node tests/types.ts` が報告している通り、現在の非 null 表明は **7 件** であり、`tests/types.ts` の `SURE_MOST` を `8 → 7` へ引き下げ可能。
3. **モバイル以外の端末実測アーカイブ拡充**: `docs/notes/benchmarks/` の実測 JSON/レポートは現在 iPhone Safari 2 件（`2026-12-03`・`2026-12-10`）のみのため、Android / Windows / macOS 実機 JSON の継続収集が望ましい。
