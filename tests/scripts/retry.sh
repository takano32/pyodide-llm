#!/usr/bin/env bash
# tests/scripts/retry.sh (T1388): unified bounded retry helper with linear/exponential backoff for CI steps.
# Usage:
#   RETRY_ATTEMPTS=3 RETRY_DELAY=5 bash tests/scripts/retry.sh <command> [args...]
set -euo pipefail
if [ "$#" -lt 1 ]; then
  echo "usage: retry.sh <command> [args...]" >&2
  exit 2
fi
max_attempts="${RETRY_ATTEMPTS:-3}"
base_delay="${RETRY_DELAY:-5}"
attempt=1
while true; do
  if "$@"; then
    exit 0
  fi
  rc=$?
  if [ "$attempt" -ge "$max_attempts" ]; then
    if [ -n "${GITHUB_ACTIONS:-}" ]; then
      echo "::error::Command failed after ${max_attempts} attempts (rc=${rc}): $*"
    else
      echo "retry.sh: failed after ${max_attempts} attempts (rc=${rc}): $*" >&2
    fi
    exit "$rc"
  fi
  delay=$((attempt * base_delay))
  if [ -n "${GITHUB_ACTIONS:-}" ]; then
    echo "::warning::Attempt ${attempt}/${max_attempts} failed (rc=${rc}); retrying in ${delay}s: $*"
  else
    echo "retry.sh: attempt ${attempt}/${max_attempts} failed (rc=${rc}); retrying in ${delay}s" >&2
  fi
  sleep "$delay"
  attempt=$((attempt + 1))
done
