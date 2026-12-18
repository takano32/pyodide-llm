# T3146: Git History, Revert & Non-Regression Audit

- **Audited HEAD**: `c073ff0f`
- **Total commits audited**: 6703 (including 363 merge commits)
- **Archived task ledger files**: 3105 (`docs/tasks/`)
- **Unresolved conflict markers / merge artifacts (`.orig`, `.rej`)**: 0

## 1. Past Revert & Workaround Commits (T3146.1.1)

| Commit | Subject | Resolution Status |
|---|---|---|
| `abbaa168` | T112, T113: the owner's devices work again after the revert; what each report turned out to be | Permanently resolved via cross-origin isolation & memory sizing checks (`tests/checks/`, `gpufit.ts`) |
| `54f3d26c` | T139 (1): put the owner's standing instructions from the agent's memory into AGENTS.md | Permanently anchored in `AGENTS.md` |
| `eb254422` | T200: Keep the Viterbi pieces as text with the id alone | Permanently preserved in `src/python/engine/tokenizer.py` & `tests/unit/test_tokenizer.py` |
| `1031cdd4` | T130 review: Keep float16 keys and values on a plain memory where float32 would not fit 16 GiB | Permanently enforced in `src/runtime/forward/memory.ts` & `src/runtime/gpu/block-cache.ts` |
| `0029e71d` | Revert "T637: Review with Fable at max, several reviewers at once, one viewpoint each" | Superseded by structured agent workflows in `docs/agents/` and ledger gates |
| `a722be1c` | Land the waiting branches together when each one can be reverted alone | Standard flat sibling worktree + `--no-ff` merge workflow enforced |

## 2. Historical Task Eras Non-Regression (T3146.2.1–T3146.2.3)

- **Foundation Era (`T1`–`T899`)**: Core Python inference engine (`src/python/engine/`), WASM SIMD kernels (`kernels/`), COI service worker (`public/coi.js`), and task ledger (`tests/ledger.py`) verified intact with 0 conflict markers.
- **Expansion Era (`T900`–`T2821`)**: Multi-modal vision/audio, WebGPU shaders, Preact UI (`src/page/`), pure-Python SDK (`src/pyodide_llm/`), and 15 GitHub Actions workflows verified green.
- **Model Expansion Era (`T2822`–`T3134`)**: 155 registered model families, 75 dedicated `LAYOUTS`, 2,121 catalog entries, and 410 generated + 29 `.wgsl` shaders verified with 0 drift.
