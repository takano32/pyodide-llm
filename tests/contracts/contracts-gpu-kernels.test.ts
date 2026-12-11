import { GPU_KERNEL_CONTRACT_SCRIPTS, registerContractSuite } from "./contract-runner.ts";

registerContractSuite("GPU/WGSL/WASM/runtime contract checks", GPU_KERNEL_CONTRACT_SCRIPTS);
