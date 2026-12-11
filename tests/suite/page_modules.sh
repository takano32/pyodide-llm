# tests/suite/page_modules.sh (T746, parallelized & split T1386):
# Node-only unit/contract checks for page, worker, GPU, and shader modules.

PAGE_MODULES_CORE=(
  tests/bench/bench.ts
  tests/runtime/page-memory.ts
  tests/lib/wake.ts
  tests/contracts/summary-check.ts
  tests/contracts/models-check.ts
  tests/checks/docs-check.ts
  tests/checks/tree-check.ts
  tests/checks/imports-check.ts
  tests/contracts/serving-check.ts
  tests/contracts/fakes-check.ts
  tests/contracts/fetching-check.ts
  tests/checks/ci-check.ts
  tests/checks/ci-wait-check.ts
  tests/types.ts
  tests/checks/dist-same-check.ts
  tests/checks/same-syntax-check.ts
  tests/contracts/contracts-check.ts
  tests/checks/dist-rules-check.ts
  tests/contracts/python-archive-check.ts
  tests/contracts/failure-check.ts
  tests/contracts/reasons-check.ts
  tests/contracts/paths-check.ts
  tests/checks/silent-check.ts
  tests/contracts/updated-check.ts
)

PAGE_MODULES_CONTRACTS=(
  tests/worker/worker-outdated-check.ts
  tests/runtime/ladder-check.ts
  tests/runtime/kept-check.ts
  tests/contracts/coi-js-check.ts
  tests/gpu/gpu-choice-check.ts
  tests/contracts/device-key-check.ts
  tests/contracts/shaders-modules-check.ts
  tests/contracts/shaders-catalogue-check.ts
  tests/runtime/layer-check.ts
  tests/worker/worker-sink-check.ts
  tests/worker/worker-check.ts
  tests/worker/worker-memory-check.ts
  tests/worker/worker-fetches-check.ts
  tests/worker/worker-conduct-check.ts
  tests/contracts/conducting-check.ts
  tests/worker/worker-modules-check.ts
  tests/worker/worker-parts-check.ts
  tests/worker/worker-init-check.ts
  tests/contracts/forward-modules-check.ts
  tests/contracts/plan-keys-check.ts
  tests/runtime/frame-check.ts
  tests/contracts/page-modules-check.ts
  tests/contracts/page-parts-check.ts
  tests/contracts/markdown-check.ts
  tests/contracts/repository-check.ts
)

PAGE_MODULES_GPU_RUNTIME=(
  tests/bench/bench-modules-check.ts
  tests/bench/bench-features-check.ts
  tests/bench/bench-info-check.ts
  tests/bench/bench-nan-check.ts
  tests/gpu/gpu-modules-check.ts
  tests/gpu/gpu-worker-parts-check.ts
  tests/gpu/gpu-forms-check.ts
  tests/gpu/gpu-tokens-check.ts
  tests/gpu/gpu-reference-check.ts
  tests/gpu/gpu-start-check.ts
  tests/gpu/gpu-check-parts-check.ts
  tests/runtime/memory-check.ts
  tests/runtime/thread-search-check.ts
  tests/runtime/threads-part-check.ts
  tests/gpu/gpu-part-check.ts
  tests/gpu/gpu-alone-check.ts
  tests/contracts/plan-facts-check.ts
  tests/runtime/layer-parts-check.ts
  tests/runtime/tensors-check.ts
  tests/kernels/kernel-registry-check.ts
  tests/contracts/sizes-check.ts
  tests/contracts/jspi-check.ts
  tests/runtime/mlx4-shader-check.ts
)

page_modules_core() {
  run_parallel_node "${PAGE_MODULES_CORE[@]}"
}

page_modules_contracts() {
  run_parallel_node "${PAGE_MODULES_CONTRACTS[@]}"
}

page_modules_gpu_runtime() {
  run_parallel_node "${PAGE_MODULES_GPU_RUNTIME[@]}"
}

page_modules() {
  run_parallel_node "${PAGE_MODULES_CORE[@]}" "${PAGE_MODULES_CONTRACTS[@]}" "${PAGE_MODULES_GPU_RUNTIME[@]}"
}
