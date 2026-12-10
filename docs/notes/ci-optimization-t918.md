# CI Optimization & Bottleneck Audit (T918)

## 1. Bottleneck Audit (`deploy.yml`, `tests.yml`, `browsers.yml`)

| Workflow | Pre-T918 Bottlenecks | Root Cause | Optimization Applied (T918) |
|---|---|---|---|
| `deploy.yml` | ~4–5 min total (`make models kernels` ~75s + `pip install` ~20s + `tests/suite.sh light` ~90s + `npm run build` ~25s + Pages upload/deploy ~60s) | No pip cache; two sequential `./.github/actions/setup` calls; `make models` & `make kernels` rebuilt from scratch on every push; no `GITHUB_STEP_SUMMARY` timing table. | Unified single `setup` call with `cache: pip`; `actions/cache@v4` for `src/runtime/built` (`kernels-*`) & `public/models` (`models-*`); `paths-ignore` expanded (`LICENSE`, `.gitignore`); `GITHUB_STEP_SUMMARY` timing table added. |
| `tests.yml` | ~5–8 min (`light`) / ~20+ min (`full` nightly) | Same duplicate setup + uncached `make models kernels` + uncached pip; missing `GITHUB_STEP_SUMMARY`. | Unified single `setup` call with `cache: pip`; shared `kernels-*` and `models-*` cache keys matching `deploy.yml` (cross-workflow cache hits); retained `naga-cli` cache (`31.0.1`); `GITHUB_STEP_SUMMARY` timing table added. |
| `preview.yml` | ~6–10 min | Duplicate setup calls + uncached `make kernels` on every manual dispatch. | Unified single `setup` call + shared `kernels-*` cache key. |
| `browsers.yml` | ~15–35 min per OS matrix job | Uncached pip install across 5 OS runners (`ubuntu-latest`, `ubuntu-24.04-arm`, `windows-latest`, `windows-11-arm`, `macos-latest`). | Automatically benefits from `cache: pip` in `.github/actions/setup/action.yml`. |
| `catalog-links.yml` | ~2–4 min | Missing `GITHUB_STEP_SUMMARY` timing output. | Added unified `GITHUB_STEP_SUMMARY` timing summary (`14/14` workflows now emit summaries). |

## 2. Shared Cache Keys

- **pip**: `actions/setup-python@v7` with `cache: pip` (`cache-dependency-path: pyproject.toml`) in `.github/actions/setup/action.yml`.
- **npm**: `actions/setup-node@v7` with `cache: npm` in `.github/actions/setup/action.yml`.
- **WASM kernels**: `kernels-${{ runner.os }}-${{ hashFiles('Makefile', 'kernels/**', 'schema/**', 'scripts/gen_schema.py', 'scripts/python_archive.py') }}` (`src/runtime/built`). On cache hit, only `python3 scripts/python_archive.py` runs (~0.3s) so `engine.zip` / `converter.zip` / `facts` stay fresh even when `src/python/` changes.
- **Test models**: `models-${{ runner.os }}-${{ hashFiles('Makefile', 'scripts/quantize.py', 'scripts/convert_hf.py') }}` (`public/models`).
- **`naga-cli`**: `naga-cli-${{ runner.os }}-31.0.1` (`.tmp/naga`).

## 3. Regression Baselines & Expected Duration Targets

| Workflow | Pre-T918 Baseline (cold) | Target Warm Cache (T918) | Regression Alert Threshold |
|---|---|---|---|
| `deploy.yml` (`build` job) | ~240–300 s | ~120–160 s (~40–50% reduction on warm cache) | > 240 s on warm cache |
| `tests.yml` (`light` dispatch) | ~240–300 s | ~130–180 s | > 260 s on warm cache |
| `preview.yml` (`stories260K`) | ~360–480 s | ~270–360 s | > 450 s on warm cache |
| Docs/ledger-only push to `main` | 0 s (skipped for `*.md`, `docs/**`) | 0 s (also skips `LICENSE`, `.gitignore`) | Must not trigger `deploy.yml` |
