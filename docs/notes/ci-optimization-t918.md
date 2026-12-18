# CI Optimization & Bottleneck Audit (T918)

## 1. Bottleneck Audit (`deploy.yml`, `tests.yml`, `browsers.yml`)

| Workflow | Pre-T918 Bottlenecks | Root Cause | Optimization Applied (T918) |
|---|---|---|---|
| `deploy.yml` | ~4–5 min total (`make models kernels` ~75s + `pip install` ~20s + `tests/suite.sh light` ~90s + `npm run build` ~25s + Pages upload/deploy ~60s) | No pip cache; two sequential `./.github/actions/setup` calls; `make models` & `make kernels` rebuilt from scratch on every push; no `GITHUB_STEP_SUMMARY` timing table. | Unified single `setup` call with `cache: pip`; `actions/cache@v4` for `src/runtime/built` (`kernels-*`) & `public/models` (`models-v3-*`); `paths-ignore` expanded (`LICENSE`, `.gitignore`); `GITHUB_STEP_SUMMARY` timing table added. |
| `tests.yml` | ~5–8 min (`light`) / ~20+ min (`full` nightly) | Same duplicate setup + uncached `make models kernels` + uncached pip; missing `GITHUB_STEP_SUMMARY`. | Unified single `setup` call with `cache: pip`; shared `kernels-*` and `models-v3-*` cache keys matching `deploy.yml` (cross-workflow cache hits); retained `naga-cli` cache (`31.0.1`); `GITHUB_STEP_SUMMARY` timing table added. |
| `preview.yml` | ~6–10 min | Duplicate setup calls + uncached `make kernels` on every manual dispatch. | Unified single `setup` call + shared `kernels-*` cache key. |
| `browsers.yml` | ~15–35 min per OS matrix job | Uncached pip install across 5 OS runners (`ubuntu-latest`, `ubuntu-24.04-arm`, `windows-latest`, `windows-11-arm`, `macos-latest`). | Automatically benefits from `cache: pip` in `.github/actions/setup/action.yml`. |
| `catalog-links.yml` | ~2–4 min | Missing `GITHUB_STEP_SUMMARY` timing output. | Added unified `GITHUB_STEP_SUMMARY` timing summary (`15/15` workflows now emit summaries). |

## 2. Shared Cache Keys

- **pip**: `actions/setup-python@v7` with `cache: pip` (`cache-dependency-path: pyproject.toml`) in `.github/actions/setup/action.yml`.
- **npm**: `actions/setup-node@v7` with `cache: npm` in `.github/actions/setup/action.yml`.
- **WASM kernels**: `kernels-${{ runner.os }}-${{ hashFiles('Makefile', 'kernels/**', 'schema/**', 'scripts/gen_schema.py', 'scripts/python_archive.py') }}` (`src/runtime/built`, ~1.6 MiB). On cache hit, only `python3 scripts/python_archive.py` runs (~0.3s) so `engine.zip` / `converter.zip` / `facts` stay fresh even when `src/python/` changes.
- **Test models**: `models-v3-${{ runner.os }}-${{ hashFiles('Makefile', 'scripts/quantize.py', 'scripts/convert_hf.py') }}` (`public/models`, `translations`, and root test `.bin`/`.f16`/`.f32` checkpoints & tokenizers).
- **`naga-cli`**: `naga-cli-${{ runner.os }}-31.0.1` (`.tmp/naga`, used in `.github/workflows/tests.yml`).
- **Playwright Chromium**: `playwright-chromium-${{ runner.os }}-${{ hashFiles('package-lock.json') }}` (`~/.cache/ms-playwright`, used in `.github/workflows/slow.yml`).

## 3. Regression Baselines & Expected Duration Targets

| Workflow | Pre-T918 Baseline (cold) | Target Warm Cache (T918) | Regression Alert Threshold |
|---|---|---|---|
| `deploy.yml` (`build` job) | ~240–300 s | ~120–160 s (~40–50% reduction on warm cache) | > 240 s on warm cache |
| `tests.yml` (`light` dispatch) | ~240–300 s | ~130–180 s | > 260 s on warm cache |
| `preview.yml` (`stories260K`) | ~360–480 s | ~270–360 s | > 450 s on warm cache |
| Docs/ledger-only push to `main` | 0 s (skipped for `*.md`, `docs/**`) | 0 s (also skips `LICENSE`, `.gitignore`) | Must not trigger `deploy.yml` |

## 4. `models-v3-` Cache & `naga-cli` Optimization Measured Results (T1407)

### `models-v3-` Cache Key & Telemetry
- Both `.github/workflows/deploy.yml` and `.github/workflows/tests.yml` share the exact key `models-v3-${{ runner.os }}-${{ hashFiles('Makefile', 'scripts/quantize.py', 'scripts/convert_hf.py') }}`, allowing `deploy.yml` and `tests.yml` to reuse each other's warmed `public/models` artifacts while isolating them from superseded `models-v1-` / `models-v2-` entries.
- On a cache miss, both workflows emit a GitHub Actions notice (`::notice::<workflow> models-v3 cache miss (cold run: ${total}s)`) and record `models=${models_hit}, kernels=${kernels_hit}, naga=${naga_hit}` inside `$GITHUB_STEP_SUMMARY` so cold vs. warm regressions are immediately separable.
- Local `src/runtime/built` artifact size (WASM kernels + `engine.zip` + `converter.zip`) measures **1.6 MiB**, keeping kernel cache restore latency sub-second.

### `naga-cli` (`31.0.1`) & `scripts/validate_wgsl.py` Optimization
- `.github/workflows/tests.yml` caches `.tmp/naga` under `naga-cli-${{ runner.os }}-31.0.1`, probes binary health with `.tmp/naga/bin/naga --version`, and wraps `cargo install naga-cli --version 31.0.1 --locked --root .tmp/naga` in a 3-attempt backoff retry loop so transient crates.io hiccups do not fail the job.
- `validate_wgsl.ts --strict-naga` validates 100% of generated WGSL shader bodies and static `.wgsl` modules with `0 skipped`.
- Local structural validation measurement (`python3 scripts/validate_wgsl.py`): **0.57 s** across **355 generated shaders + 25 `.wgsl` modules** (`0 errors, 0 skipped`).

| Component | Cache Key / Scope | Cold Cost | Warm / Local Measured | Verification Coverage |
|---|---|---|---|---|
| `models-v3-` (`public/models`) | `models-v3-${os}-${hash(Makefile, quantize.py, convert_hf.py)}` | ~60–75 s | ~2–5 s restore | Shared across `deploy.yml` & `tests.yml` |
| `kernels-` (`src/runtime/built`) | `kernels-${os}-${hash(Makefile, kernels, schema, ...)}` | ~20–30 s | ~1 s restore (1.6 MiB) + ~0.3 s `python_archive.py` | Shared across `deploy.yml`, `tests.yml`, `preview.yml` |
| `naga-cli` (`.tmp/naga`) | `naga-cli-${os}-31.0.1` | ~90–140 s (`cargo install`) | ~2 s restore + `validate_wgsl.ts` (0.57 s structural / ~3–5 s strict naga) | 355 generated shaders + 25 `.wgsl` modules (`0 skipped`) |

## 5. GitHub Actions 10 GiB Cache Cap & Stale Cache Pruning (T1410)

- GitHub Actions enforces a **10 GiB** per-repository cache cap and auto-evicts caches unused for 7 days; stale `models-v1-`, `models-v2-`, and legacy unversioned `models-<OS>-` entries can otherwise crowd out active `models-v3-`, `kernels-`, and `naga-cli-` caches.
- `scripts/prune_ci_caches.py` inspects `repos/{owner}/{repo}/actions/caches` and builds a safe eviction plan:
  1. Always marks superseded `models-v1-` / `models-v2-` / unversioned `models-<OS>-` entries for deletion.
  2. When remaining total exceeds the **8 GiB** soft cap, evicts oldest `last_accessed_at` entries while keeping at least 1 newest entry per active family (`models-v3-`, `kernels-`, `naga-cli-`).
- Dry-run audit: `python3 scripts/prune_ci_caches.py`
- Apply cleanup: `python3 scripts/prune_ci_caches.py --apply`

## 6. 照合メモ（T2919）

- 現行ワークフロー（`.github/workflows/` 全 15 ファイル）と `.github/actions/setup/action.yml`・`scripts/prune_ci_caches.py`・`scripts/validate_wgsl.py` を照合済み。
- `15/15` ワークフローの `GITHUB_STEP_SUMMARY` 出力、`actions/setup-python@v7`・`actions/setup-node@v7`・`actions/cache@v4`、各キャッシュキー（`kernels-` / `models-v3-` / `naga-cli-` / `playwright-chromium-`）、`validate_wgsl.ts`（355 generated shaders + 25 `.wgsl` modules）がいずれも現行実装と一致。
- ワークフロー整合チェック: `node tests/checks/workflows-check.ts` および `python3 scripts/ci/check_workflows.py`（`npm run contracts` にも含まれる）。
