# tests/suite/runner.sh (T746): shared execution helpers, timeout wrappers, and timing summary.
# T384: no test waits forever. One run of the full suite stood still for 88 minutes after a test's last line with nothing
# in the log to say where (run 38024999470). Every node of the suite has a limit (TEST_LIMIT seconds, 30 minutes: the
# longest test takes about ten); at the limit tests/lib/limited.ts prints where the test stood and what kept it alive, and
# kills it, which fails the suite.
node() {
  # (T584: with RUNTIME=bun, the tests Bun cannot run are left out, each with a line that says so: TASKS.md's T585)
  if [ "${RUNTIME:-node}" = bun ] && [ -n "${BUN_LEAVES[$1]:-}" ]; then echo "$1: left out with Bun (${BUN_LEAVES[$1]})"; return 0; fi
  command "${RUNTIME:-node}" tests/lib/limited.ts "${TEST_LIMIT:-1800}" "$@"
}
# T584: what Bun (1.4.4) cannot run, and why
declare -A BUN_LEAVES=(
  [tests/runtime/memory-check.ts]="its WebAssembly memory grows by a copy, about a second a time for a 1.8 GB model: past the limit"
  [tests/kernels/blocks-forward-check.ts]="its 64-bit WebAssembly memory is off (BUN_JSC_useWasmMemory64), and on a shared one posted to a worker arrives 32-bit: oven-sh/bun#45739"
)
# T266: a Python script with a limit, as node() has (tests/lib/limited.ts runs Node alone): at the limit faulthandler prints
# where every thread stood and exits 1. FORMATS_LIMIT seconds, 30 minutes (the job's limit is 90)
python_limited() {
  local seconds=$1
  shift
  python -c 'import faulthandler, os, runpy, sys
faulthandler.dump_traceback_later(int(sys.argv[1]), exit=True)
sys.argv = sys.argv[2:]
sys.path.insert(0, os.path.dirname(os.path.abspath(sys.argv[0])))
runpy.run_path(sys.argv[0], run_name="__main__")' "$seconds" "$@"
}
formats() {
  # (the downloads in .tmp, transformers' own files too: nothing under $HOME)
  HF_HOME="$PWD/.tmp/hf" PYTHONPATH="$PWD/.tmp/numba-site${PYTHONPATH:+:$PYTHONPATH}" \
    python_limited "${FORMATS_LIMIT:-1800}" tests/eval/format_check.py "$@" .tmp/format-check
}
# each part's name and seconds, for the log (tests/checks/ci.ts reads the lines that start with "suite:" and "--- ")
part() {
  local name=$1 began=$SECONDS
  shift
  echo "--- $name"
  if [ -n "${GITHUB_ACTIONS:-}" ]; then
    local log=".tmp/part-last.log" rc=0
    mkdir -p .tmp
    set +e
    ( set -e; "$@" ) 2>&1 | tee "$log"
    rc=${PIPESTATUS[0]}
    set -e
    if [ "$rc" -ne 0 ]; then
      local tail_msg
      tail_msg=$(tail -n 25 "$log" | tr '\n' '|' | sed 's/%/%25/g; s/\r//g')
      echo "::error title=Failed part: $name::$tail_msg"
      return "$rc"
    fi
  else
    "$@"
  fi
  echo "--- $name: $((SECONDS - began)) s"
}


# T1386: bounded-concurrency parallel Node test runner with deterministic log replay.
# Controlled by SUITE_JOBS (default: min(nproc, 4); set SUITE_JOBS=1 for serial debugging).
default_suite_jobs() {
  if [ -n "${SUITE_JOBS:-}" ]; then
    echo "$SUITE_JOBS"
    return
  fi
  local cpus=4
  if command -v nproc >/dev/null 2>&1; then
    cpus=$(nproc)
  elif command -v sysctl >/dev/null 2>&1; then
    cpus=$(sysctl -n hw.ncpu 2>/dev/null || echo 4)
  fi
  if [ "$cpus" -gt 4 ]; then cpus=4; fi
  if [ "$cpus" -lt 1 ]; then cpus=1; fi
  echo "$cpus"
}

run_parallel_node() {
  local jobs
  jobs=$(default_suite_jobs)
  if [ "$jobs" -le 1 ] || [ "$#" -le 1 ]; then
    local t
    for t in "$@"; do
      node "$t"
    done
    return 0
  fi
  local tmpdir=".tmp/suite-par-$$"
  mkdir -p "$tmpdir"
  local -a pids=() tests=("$@") logs=()
  local i=0 active=0 rc=0 idx pid
  for t in "${tests[@]}"; do
    local log="$tmpdir/${i}.log"
    logs+=("$log")
    ( node "$t" ) >"$log" 2>&1 &
    pids+=("$!")
    i=$((i + 1))
    active=$((active + 1))
    if [ "$active" -ge "$jobs" ]; then
      wait -n 2>/dev/null || true
      active=$((active - 1))
    fi
  done
  local -a failed=()
  for idx in "${!pids[@]}"; do
    pid="${pids[$idx]}"
    if ! wait "$pid"; then
      rc=1
      failed+=("${tests[$idx]}")
    fi
    cat "${logs[$idx]}"
  done
  rm -rf "$tmpdir"
  if [ "$rc" -ne 0 ]; then
    echo "run_parallel_node: failed (${#failed[@]}): ${failed[*]}" >&2
    return "$rc"
  fi
}
