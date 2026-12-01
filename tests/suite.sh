#!/usr/bin/env bash
# tests/suite.sh (T193, refactored T746): orchestrator for light, full, and modules test profiles.
#
#   bash tests/suite.sh light    deploy-gating suite (pytest, page/runtime modules, smoke, kernels)
#   bash tests/suite.sh full     light + heavier forward/threads/reference/format checks
#   bash tests/suite.sh modules  fast Node-only page/runtime contract checks (no models/kernels required)
set -euo pipefail
suite=${1:-}
case "$suite" in
  light | full | modules) ;;
  *) echo "usage: bash tests/suite.sh light|full|modules (not '$suite')" >&2; exit 2 ;;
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
  modules) part "unit tests of the page's modules" page_modules ;;
  light)   run_light_suite ;;
  full)    run_light_suite; run_full_suite ;;
esac
echo "suite: $suite passed in $SECONDS s"
