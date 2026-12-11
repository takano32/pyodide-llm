#!/usr/bin/env bash
# tests/suite.sh (T193, refactored T746, parallelized T1386): orchestrator for light, full, and modules test profiles.
#
#   bash tests/suite.sh light              deploy-gating suite (pytest, page/runtime modules, smoke, kernels)
#   bash tests/suite.sh full               light + heavier forward/threads/reference/format checks
#   bash tests/suite.sh modules            fast Node-only page/runtime contract checks (parallelized via SUITE_JOBS)
#   bash tests/suite.sh modules-core       core/type/checks subset of modules
#   bash tests/suite.sh modules-contracts  worker/page/contract subset of modules
#   bash tests/suite.sh modules-gpu        GPU/runtime/bench subset of modules
set -euo pipefail
suite=${1:-}
case "$suite" in
  light | full | modules | modules-core | modules-contracts | modules-gpu) ;;
  *) echo "usage: bash tests/suite.sh light|full|modules|modules-core|modules-contracts|modules-gpu (not '$suite')" >&2; exit 2 ;;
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
  full)              run_light_suite; run_full_suite ;;
esac
echo "suite: $suite passed in $SECONDS s"
