#!/usr/bin/env bash
# tests/suite.sh (T193, refactored T746, parallelized T1386): orchestrator for light, full, and modules test profiles.
#
#   bash tests/suite.sh light                   deploy-gating suite (pytest, page/runtime modules, smoke, kernels)
#   bash tests/suite.sh full                    light + heavier forward/threads/reference/format checks
#   bash tests/suite.sh full-core               full subset: workflow/doc/names/site-forward/gpu-default/site-threads
#   bash tests/suite.sh full-families-a         full subset: made-up Qwen3.5/ternary/rotated/LFM2 forward + threads
#   bash tests/suite.sh full-families-b         full subset: made-up Gemma/Spark/SmolLM3 forward + threads + 27B/Saluki dry
#   bash tests/suite.sh full-unicode            full subset: EVERY_CODE_POINT bytebpe + tokenizer checks
#   bash tests/suite.sh full-formats [--shard K/N] full subset: format_check.py (optionally sharded)
#   bash tests/suite.sh modules                 fast Node-only page/runtime contract checks (parallelized via SUITE_JOBS)
#   bash tests/suite.sh modules-core            core/type/checks subset of modules
#   bash tests/suite.sh modules-contracts       worker/page/contract subset of modules
#   bash tests/suite.sh modules-gpu             GPU/runtime/bench subset of modules
set -euo pipefail
suite=${1:-}
shift || true
case "$suite" in
  light | full | full-core | full-families-a | full-families-b | full-unicode | full-formats | modules | modules-core | modules-contracts | modules-gpu) ;;
  *) echo "usage: bash tests/suite.sh light|full|full-core|full-families-a|full-families-b|full-unicode|full-formats|modules|modules-core|modules-contracts|modules-gpu (not '$suite')" >&2; exit 2 ;;
esac
echo "suite: $suite, starting"
SUITE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/suite" && pwd)"
# shellcheck source=tests/suite/runner.sh
source "$SUITE_DIR/runner.sh"
# shellcheck source=tests/suite/page_modules.sh
source "$SUITE_DIR/page_modules.sh"
# shellcheck source=tests/suite/light.sh
source "$SUITE_DIR/light.sh"
# shellcheck source=tests/suite/full.sh
source "$SUITE_DIR/full.sh"

case "$suite" in
  modules)           part "unit tests of the page's modules" page_modules ;;
  modules-core)      part "unit tests of the page's modules (core)" page_modules_core ;;
  modules-contracts) part "unit tests of the page's modules (contracts)" page_modules_contracts ;;
  modules-gpu)       part "unit tests of the page's modules (gpu/runtime)" page_modules_gpu_runtime ;;
  light)             run_light_suite ;;
  full-core)         run_full_core ;;
  full-families-a)   run_full_families_a ;;
  full-families-b)   run_full_families_b ;;
  full-unicode)      run_full_unicode ;;
  full-formats)      run_full_formats "$@" ;;
  full)              run_light_suite; run_full_suite ;;
esac
echo "suite: $suite passed in $SECONDS s"
