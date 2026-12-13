# WASM64・Relaxed SIMD・COOP/COEP ブラウザ互換早見表（T2971）

`pyodide-llm` の CPU 推論カーネル（AssemblyScript → WebAssembly）およびマルチスレッド実行（`SharedArrayBuffer`）に関する機能判定・ブラウザ互換・フォールバック経路の早見表。

## 1. ブラウザ互換マトリクス

| 機能 | 主な用途 | Chrome / Edge (Chromium) | Firefox | Safari / WebKit | 未対応時のフォールバック |
| --- | --- | --- | --- | --- | --- |
| **WebAssembly SIMD128** | 標準 CPU カーネル（`simdkernel_*.wasm`・`blockkernel_*.wasm`・`simdkernel.so`） | 対応 | 対応 | 対応 | 必須前提（Python 側は `simdkernel.so` 失敗時に NumPy へフォールバック） |
| **Relaxed SIMD** (`relaxed-simd`) | int8 / ブロック量子化の高速内積（`simdkernel_relaxed_*.wasm`・`blockkernel_relaxed_*.wasm`） | 対応 | 対応 | **非対応** | `compileKernels()` / `compileBlocks()` で `relaxed = null` となり通常 SIMD128（`matmul_q8` 等）へ自動フォールバック |
| **WASM64 / Memory64** (`address: "i64"`) | 4 GiB 超モデル（最大 262,144 ページ = 16 GiB、Chrome 上限）の CPU 展開（`*_plain64.wasm` / `*_shared64.wasm`） | 対応 | 対応 | **非対応**（32-bit 上限 65,536 ページ = 4 GiB） | `memory64()` が `false` の場合は 32-bit カーネルのみ使用。4 GiB 超モデル・`wide: true` モデルは `src/models/memory.ts` で「Chrome and Firefox」案内 |
| **COOP/COEP & `SharedArrayBuffer`** | CPU ソフトウェアスレッド並列実行（`*_shared*.wasm`）および `/benchmark/` の GPU ブリッジ | 対応（`require-corp` / `credentialless`） | 対応（`require-corp` / `credentialless`） | 対応（`require-corp` のみ。**`credentialless` 非対応**） | `self.crossOriginIsolated` が `false` なら 1 スレッド（`*_plain*.wasm`）で動作継続 |

## 2. カーネルビルド成果物と実行時選択ロジック

### 2.1 生成カーネル（`Makefile` `make kernels` → `kernels/build.py`）

`kernels/build.py` は以下の軸の直積で WebAssembly バイナリを `src/runtime/built/` へ生成する（リポジトリ非コミット）:

- **メモリ種別**: `plain`（非共有・単スレッド） / `shared`（`SharedArrayBuffer`・並列スレッド、`--enable-threads`）
- **アドレス幅**: 32-bit（接尾辞なし、最大 4 GiB） / 64-bit（接尾辞 `64`、`--transform kernels/wasm64.ts` + `--enable-memory64`）
- **命令セット**: 標準 SIMD128（`simdkernel_<kind>.wasm` / `blockkernel_<kind>.wasm`） / Relaxed SIMD（`simdkernel_relaxed_<kind>.wasm` / `blockkernel_relaxed_<kind>.wasm`）
- **Python 側カーネル**: `simdkernel.so`（Pyodide の `ctypes` 経由。非 Relaxed SIMD のみ。Relaxed 版を `.so` にしないのは、非対応ブラウザで Pyodide が wheel 展開時に事前ロードして失敗するのを防ぐため）

### 2.2 実行時の機能検出とフォールバック順序

1. **Relaxed SIMD 判定（`src/runtime/forward.ts`・`src/page/diagnostics.ts`）**:
   - `compileKernels()` / `compileBlocks()` が `new WebAssembly.Module(relaxed)` を `try/catch` でコンパイルし、Safari 等の非対応ブラウザでは例外を握りつぶして `relaxed: null` を返す。
   - `src/runtime/worker/pool.ts` は `Boolean(jsKernels?.relaxed) && !without.includes("relaxed")` で有効化し、無効時は通常 SIMD128 経路へ切り替える。
   - 診断画面（`src/page/diagnostics.ts`）では `f32x4.relaxed_madd`（`0xfd 0x85 0x02`）を含む最小 WASM モジュールで事前プローブする。
2. **WASM64（Memory64）判定（`src/runtime/forward/memory.ts`・`src/runtime/worker/runtime.ts`）**:
   - `memory64()` が `new WebAssembly.Memory({ initial: 1n, maximum: 1n, address: "i64" })` 相当（`createWideMemory`）の生成可否を判定する（`PAGES_32 = 65536` = 4 GiB、`PAGES_64 = 262144` = 16 GiB）。
   - `src/runtime/worker/runtime.ts` は `forwardModule?.memory64()` が `true` のときのみ `simdkernel_plain64.wasm`（および隔離済みなら `simdkernel_shared64.wasm`）を追加ロードし、`wideKernels` を構築する。
   - 32-bit 環境では `checkWasm32HeapFit()` によりヒープ上限（2 GiB / 4 GiB）と安全余裕（`WASM32_SAFETY_HEADROOM`）を検証する。
3. **マルチスレッド（`SharedArrayBuffer`）判定（`src/runtime/worker/runtime.ts`・`src/runtime/worker/pool.ts`）**:
   - `self.crossOriginIsolated` が `true` の場合のみ `simdkernel_shared.wasm`（および WASM64 対応時は `simdkernel_shared64.wasm`）を読み込む。
   - `sharedWanted()` は `Boolean(sharedKernels && self.crossOriginIsolated && threadsRequest?.fixed !== 1)` かつ `memory.buffer instanceof SharedArrayBuffer` のときに並列プールを使い、条件を満たさない場合は単スレッド（`plain`）へ安全にフォールバックする。

## 3. COOP/COEP 配信と Service Worker（`public/coi.js`・`src/page/isolation.ts`）

GitHub Pages 等の静的ホスティングはカスタム HTTP レスポンスヘッダを返せないため、`public/coi.js`（Service Worker）が全レスポンスへ以下を付与してクロスオリジン隔離を成立させる:

- `Cross-Origin-Opener-Policy: same-origin`
- `Cross-Origin-Embedder-Policy: require-corp`（WebKit が `credentialless` 未対応のため `require-corp` を採用）
- `Cross-Origin-Resource-Policy: cross-origin`（jsDelivr の Pyodide や Hugging Face からの取得レスポンスをページへ渡すため）

### 初回訪問・障害時のフォールバック動作（`src/page/isolation.ts`・`src/page/receiver.ts`）

1. **初回ロード**: `isolating()` が `coi.js?v=<__BUILD__>` を登録し、`navigator.serviceWorker.ready` 後に `sessionStorage` の `coi-reloaded` を立てて **1 タブにつき最大 1 回** リロードする（無限リロード防止）。
2. **隔離不成立時**: リロード後も `self.crossOriginIsolated === false`（プライベートブラウジングで Service Worker 登録不可など）の場合はエラーにせず、そのまま 1 スレッドモードで続行する。
3. **Pyodide 起動失敗時の自動解除**: 隔離下で Pyodide 読み込みに失敗すると `src/page/receiver.ts` が `sessionStorage` に `coi-fallback=1` を記録し、次回 `isolating()` が Service Worker を解除（`unregistered()`）して非隔離（1 スレッド）へ自動フォールバックする。

## 4. トラブルシュート用クエリパラメータと検証コマンド

| クエリ / コマンド | 役割 |
| --- | --- |
| `?coi=off` | `public/coi.js` を登録解除し、非隔離・1 スレッドで実行 |
| `?offline=off` | `coi.js` へ `offline=0` を渡し、オフラインキャッシュ（`offline-v1`）を無効化 |
| `?without=relaxed` | Relaxed SIMD 経路を明示的に無効化し、通常 SIMD128 カーネルを強制 |
| `?threads=1` | 隔離環境でも CPU スレッド数を 1 に固定 |
| `node tests/contracts/coi-check.ts` | `coi.js` / COOP/COEP 隔離・フォールバック契約の検証（CI: `.github/workflows/coi.yml`） |
| `node tests/contracts/kernel-exports-parity-check.ts` | 生成済み `simdkernel*` / `blockkernel*` エクスポート整合性の検証 |
| `node tests/bench/bench-check.ts --dist chromium --quick` | `device` ステップで `crossOriginIsolated` / `sharedMemory` / `relaxedSimd` / `memory64` を実ブラウザ確認 |
