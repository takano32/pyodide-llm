// worker/speculative.ts (T3141.1.1): Typed RPC protocol, state management, and Pyodide execution handlers
// wiring `src/python/engine/speculative.py` (SpeculativeDecoder & speedup estimation) into the worker.

import {
  resolveDefaultRpcRuntime,
  resolveDefaultRpcTargetModel,
  rpcAssertPositiveInt,
  rpcCallKwargs,
  rpcCallMethod,
  rpcCheckAborted,
  rpcDestroyProxy,
  rpcErrorText,
  rpcGetAttr,
  rpcIsObject,
  rpcReadNumber,
  rpcReadNumberArray,
  rpcToPlainObject,
  type RpcExecutionOptions,
  type RpcPyodideLike,
  type RpcRequestId,
} from "./rpc-helpers.ts";

export const SPECULATIVE_RPC_COMMANDS = [
  "speculative_configure",
  "speculative_generate",
  "speculative_estimate",
  "speculative_status",
  "speculative_clear",
] as const;

export type SpeculativeRpcCommand = (typeof SPECULATIVE_RPC_COMMANDS)[number];

export type SpeculativeConfigState = {
  draftModelId: string;
  targetModelId: string;
  k: number;
  temperature: number;
  stopTokens: number[];
};

export type SpeculativeStatsView = {
  rounds: number;
  drafted: number;
  accepted: number;
  emitted: number;
  acceptance_rate: number;
  verify_batch_calls: number;
  verify_sequential_calls: number;
};

export type SpeculativeConfigureRequest = {
  type: "speculative_configure";
  request_id?: RpcRequestId;
  draft_model_id: string;
  target_model_id: string;
  k?: number;
  temperature?: number;
  stop_tokens?: readonly number[];
};

export type SpeculativeGenerateRequest = {
  type: "speculative_generate";
  request_id?: RpcRequestId;
  prompt_tokens: readonly number[];
  max_new_tokens: number;
  k?: number;
  temperature?: number;
  stop_tokens?: readonly number[];
};

export type SpeculativeEstimateRequest = {
  type: "speculative_estimate";
  request_id?: RpcRequestId;
  alpha: number;
  k?: number;
  draft_to_target_speed?: number;
  batch_verify_cost_ratio?: number;
};

export type SpeculativeStatusRequest = {
  type: "speculative_status";
  request_id?: RpcRequestId;
};

export type SpeculativeClearRequest = {
  type: "speculative_clear";
  request_id?: RpcRequestId;
};

export type SpeculativeRpcRequest =
  | SpeculativeConfigureRequest
  | SpeculativeGenerateRequest
  | SpeculativeEstimateRequest
  | SpeculativeStatusRequest
  | SpeculativeClearRequest;

export type SpeculativeRpcProgress = {
  type: "speculative_progress";
  stage: "configuring" | "decoding" | "complete";
  message: string;
  emitted?: number;
  accepted?: number;
  request_id?: RpcRequestId;
};

export type SpeculativeConfiguredResponse = {
  type: "speculative_configured";
  config: SpeculativeConfigState;
  request_id?: RpcRequestId;
};

export type SpeculativeGeneratedResponse = {
  type: "speculative_generated";
  tokens: number[];
  stats: SpeculativeStatsView;
  request_id?: RpcRequestId;
};

export type SpeculativeEstimateResponse = {
  type: "speculative_estimate";
  alpha: number;
  k: number;
  expected_tokens_per_round: number;
  estimated_speedup: number;
  request_id?: RpcRequestId;
};

export type SpeculativeStatusResponse = {
  type: "speculative_status";
  configured: boolean;
  config: SpeculativeConfigState | null;
  last_stats: SpeculativeStatsView | null;
  request_id?: RpcRequestId;
};

export type SpeculativeClearedResponse = {
  type: "speculative_cleared";
  cleared: boolean;
  request_id?: RpcRequestId;
};

export type SpeculativeRpcError = {
  type: "error";
  command: SpeculativeRpcCommand;
  message: string;
  request_id?: RpcRequestId;
};

export type SpeculativeRpcResponse =
  | SpeculativeConfiguredResponse
  | SpeculativeGeneratedResponse
  | SpeculativeEstimateResponse
  | SpeculativeStatusResponse
  | SpeculativeClearedResponse
  | SpeculativeRpcError;

export type SpeculativeExecutionOptions = RpcExecutionOptions<SpeculativeRpcProgress> & {
  draftModel?: unknown;
  targetModel?: unknown;
};

let activeSpeculativeConfig: SpeculativeConfigState | null = null;
let lastSpeculativeStats: SpeculativeStatsView | null = null;

export const speculativeConfigNow = (): SpeculativeConfigState | null =>
  activeSpeculativeConfig
    ? { ...activeSpeculativeConfig, stopTokens: [...activeSpeculativeConfig.stopTokens] }
    : null;

export const speculativeStatsNow = (): SpeculativeStatsView | null =>
  lastSpeculativeStats ? { ...lastSpeculativeStats } : null;

export function clearSpeculativeState(): boolean {
  const hadState = activeSpeculativeConfig !== null || lastSpeculativeStats !== null;
  activeSpeculativeConfig = null;
  lastSpeculativeStats = null;
  return hadState;
}

export function buildSpeculativeConfigureRequest(
  options: Omit<SpeculativeConfigureRequest, "type">,
): SpeculativeConfigureRequest {
  if (typeof options.draft_model_id !== "string" || !options.draft_model_id.trim()) {
    throw new Error("buildSpeculativeConfigureRequest requires a non-empty draft_model_id.");
  }
  if (typeof options.target_model_id !== "string" || !options.target_model_id.trim()) {
    throw new Error("buildSpeculativeConfigureRequest requires a non-empty target_model_id.");
  }
  if (options.k !== undefined) rpcAssertPositiveInt(options.k, "speculative k");
  if (options.temperature !== undefined && (!Number.isFinite(options.temperature) || options.temperature < 0)) {
    throw new Error(`Invalid speculative temperature: ${String(options.temperature)}`);
  }
  return { type: "speculative_configure", ...options };
}

export function buildSpeculativeGenerateRequest(
  options: Omit<SpeculativeGenerateRequest, "type">,
): SpeculativeGenerateRequest {
  if (!Array.isArray(options.prompt_tokens) || options.prompt_tokens.length === 0) {
    throw new Error("buildSpeculativeGenerateRequest requires non-empty prompt_tokens.");
  }
  for (const tok of options.prompt_tokens) {
    if (!Number.isInteger(tok) || tok < 0) {
      throw new Error(`Invalid prompt token id: ${String(tok)}`);
    }
  }
  rpcAssertPositiveInt(options.max_new_tokens, "max_new_tokens");
  if (options.k !== undefined) rpcAssertPositiveInt(options.k, "speculative k");
  if (options.temperature !== undefined && (!Number.isFinite(options.temperature) || options.temperature < 0)) {
    throw new Error(`Invalid speculative temperature: ${String(options.temperature)}`);
  }
  return { type: "speculative_generate", ...options };
}

export function buildSpeculativeEstimateRequest(
  options: Omit<SpeculativeEstimateRequest, "type">,
): SpeculativeEstimateRequest {
  if (!Number.isFinite(options.alpha) || options.alpha < 0 || options.alpha > 1) {
    throw new Error(`alpha must be in [0, 1], got ${String(options.alpha)}`);
  }
  if (options.k !== undefined) rpcAssertPositiveInt(options.k, "speculative k");
  if (
    options.draft_to_target_speed !== undefined &&
    (!Number.isFinite(options.draft_to_target_speed) || options.draft_to_target_speed <= 0)
  ) {
    throw new Error(`draft_to_target_speed must be positive, got ${String(options.draft_to_target_speed)}`);
  }
  if (
    options.batch_verify_cost_ratio !== undefined &&
    (!Number.isFinite(options.batch_verify_cost_ratio) || options.batch_verify_cost_ratio <= 0)
  ) {
    throw new Error(`batch_verify_cost_ratio must be positive, got ${String(options.batch_verify_cost_ratio)}`);
  }
  return { type: "speculative_estimate", ...options };
}

export function isSpeculativeRpcResponse(value: unknown): value is SpeculativeRpcResponse {
  if (!rpcIsObject(value)) return false;
  const kind = Reflect.get(value, "type");
  if (kind === "speculative_configured") return rpcIsObject(Reflect.get(value, "config"));
  if (kind === "speculative_generated") {
    return Array.isArray(Reflect.get(value, "tokens")) && rpcIsObject(Reflect.get(value, "stats"));
  }
  if (kind === "speculative_estimate") {
    return (
      typeof Reflect.get(value, "expected_tokens_per_round") === "number" &&
      typeof Reflect.get(value, "estimated_speedup") === "number"
    );
  }
  if (kind === "speculative_status") return typeof Reflect.get(value, "configured") === "boolean";
  if (kind === "speculative_cleared") return typeof Reflect.get(value, "cleared") === "boolean";
  if (kind === "error") {
    const cmd = Reflect.get(value, "command");
    return (
      typeof cmd === "string" &&
      SPECULATIVE_RPC_COMMANDS.some((entry) => entry === cmd) &&
      typeof Reflect.get(value, "message") === "string"
    );
  }
  return false;
}

function specResolveRuntime(provided?: RpcPyodideLike): RpcPyodideLike {
  const runtime = provided ?? resolveDefaultRpcRuntime();
  if (!runtime) {
    throw new Error("Pyodide runtime is not ready for speculative decoding RPC.");
  }
  return runtime;
}

function specExtractStats(rawStats: unknown): SpeculativeStatsView {
  const plain = rpcToPlainObject(rawStats);
  const rounds = plain ? rpcReadNumber(plain, "rounds", 0) : Number(rpcGetAttr(rawStats, "rounds") ?? 0);
  const drafted = plain ? rpcReadNumber(plain, "drafted", 0) : Number(rpcGetAttr(rawStats, "drafted") ?? 0);
  const accepted = plain ? rpcReadNumber(plain, "accepted", 0) : Number(rpcGetAttr(rawStats, "accepted") ?? 0);
  const emitted = plain ? rpcReadNumber(plain, "emitted", 0) : Number(rpcGetAttr(rawStats, "emitted") ?? 0);
  const verifyBatch = plain
    ? rpcReadNumber(plain, "verify_batch_calls", 0)
    : Number(rpcGetAttr(rawStats, "verify_batch_calls") ?? 0);
  const verifySeq = plain
    ? rpcReadNumber(plain, "verify_sequential_calls", 0)
    : Number(rpcGetAttr(rawStats, "verify_sequential_calls") ?? 0);
  const rawRate = plain ? Reflect.get(plain, "acceptance_rate") : rpcGetAttr(rawStats, "acceptance_rate");
  const acceptanceRate =
    typeof rawRate === "number" && Number.isFinite(rawRate) ? rawRate : drafted > 0 ? accepted / drafted : 0;
  return {
    rounds,
    drafted,
    accepted,
    emitted,
    acceptance_rate: acceptanceRate,
    verify_batch_calls: verifyBatch,
    verify_sequential_calls: verifySeq,
  };
}

/** Execute a typed speculative decoding RPC command against Python `engine/speculative.py`. */
export async function executeSpeculativeRpc(
  request: SpeculativeRpcRequest,
  options: SpeculativeExecutionOptions = {},
): Promise<SpeculativeRpcResponse> {
  const reqId = request.request_id;
  try {
    rpcCheckAborted(options.signal, `Speculative RPC (${request.type})`);

    if (request.type === "speculative_clear") {
      const cleared = clearSpeculativeState();
      return reqId !== undefined
        ? { type: "speculative_cleared", cleared, request_id: reqId }
        : { type: "speculative_cleared", cleared };
    }

    if (request.type === "speculative_status") {
      const cfg = speculativeConfigNow();
      const stats = speculativeStatsNow();
      return reqId !== undefined
        ? { type: "speculative_status", configured: cfg !== null, config: cfg, last_stats: stats, request_id: reqId }
        : { type: "speculative_status", configured: cfg !== null, config: cfg, last_stats: stats };
    }

    if (request.type === "speculative_configure") {
      const validated = buildSpeculativeConfigureRequest({
        draft_model_id: request.draft_model_id,
        target_model_id: request.target_model_id,
        k: request.k,
        temperature: request.temperature,
        stop_tokens: request.stop_tokens,
        request_id: reqId,
      });
      options.onProgress?.({
        type: "speculative_progress",
        stage: "configuring",
        message: `Configured speculative pair ${validated.draft_model_id} -> ${validated.target_model_id}`,
        ...(reqId !== undefined && { request_id: reqId }),
      });
      activeSpeculativeConfig = {
        draftModelId: validated.draft_model_id,
        targetModelId: validated.target_model_id,
        k: validated.k ?? 4,
        temperature: validated.temperature ?? 0.0,
        stopTokens: validated.stop_tokens ? [...validated.stop_tokens] : [],
      };
      const snapshot = speculativeConfigNow();
      if (!snapshot) throw new Error("Speculative configuration state missing.");
      return reqId !== undefined
        ? { type: "speculative_configured", config: snapshot, request_id: reqId }
        : { type: "speculative_configured", config: snapshot };
    }

    const runtime = specResolveRuntime(options.pyodide);
    const specMod = runtime.pyimport("engine.speculative");
    try {
      if (request.type === "speculative_estimate") {
        const validated = buildSpeculativeEstimateRequest({
          alpha: request.alpha,
          k: request.k,
          draft_to_target_speed: request.draft_to_target_speed,
          batch_verify_cost_ratio: request.batch_verify_cost_ratio,
          request_id: reqId,
        });
        const k = validated.k ?? activeSpeculativeConfig?.k ?? 4;
        const expected = rpcCallKwargs(specMod, "expected_tokens_per_round", [validated.alpha], { k });
        const speedup = rpcCallKwargs(specMod, "estimate_batch_speculative_speedup", [validated.alpha], {
          k,
          ...(validated.draft_to_target_speed !== undefined && {
            draft_to_target_speed: validated.draft_to_target_speed,
          }),
          ...(validated.batch_verify_cost_ratio !== undefined && {
            batch_verify_cost_ratio: validated.batch_verify_cost_ratio,
          }),
        });
        if (typeof expected !== "number" || typeof speedup !== "number") {
          throw new Error("Python speculative estimation did not return numeric metrics.");
        }
        return reqId !== undefined
          ? {
              type: "speculative_estimate",
              alpha: validated.alpha,
              k,
              expected_tokens_per_round: expected,
              estimated_speedup: speedup,
              request_id: reqId,
            }
          : {
              type: "speculative_estimate",
              alpha: validated.alpha,
              k,
              expected_tokens_per_round: expected,
              estimated_speedup: speedup,
            };
      }

      const validated = buildSpeculativeGenerateRequest({
        prompt_tokens: request.prompt_tokens,
        max_new_tokens: request.max_new_tokens,
        k: request.k,
        temperature: request.temperature,
        stop_tokens: request.stop_tokens,
        request_id: reqId,
      });

      const draftModel = options.draftModel;
      const targetModel = options.targetModel ?? resolveDefaultRpcTargetModel();
      if (!draftModel) {
        throw new Error("Speculative decoding requires a loaded draftModel.");
      }
      if (!targetModel) {
        throw new Error("Speculative decoding requires a loaded targetModel.");
      }

      const k = validated.k ?? activeSpeculativeConfig?.k ?? 4;
      const temperature = validated.temperature ?? activeSpeculativeConfig?.temperature ?? 0.0;
      const stopTokens = validated.stop_tokens ?? activeSpeculativeConfig?.stopTokens ?? [];

      options.onProgress?.({
        type: "speculative_progress",
        stage: "decoding",
        message: `Running speculative decoding (k=${k}, max_new_tokens=${validated.max_new_tokens})`,
        ...(reqId !== undefined && { request_id: reqId }),
      });

      const decoderProxy = rpcCallMethod(specMod, "SpeculativeDecoder", [draftModel, targetModel, k]);
      try {
        rpcCheckAborted(options.signal, "Speculative generate");
        const emittedProxy = rpcCallKwargs(decoderProxy, "generate", [validated.prompt_tokens, validated.max_new_tokens], {
          temperature,
          stop_tokens: stopTokens,
        });
        let tokens: number[];
        try {
          tokens = rpcReadNumberArray(emittedProxy);
        } finally {
          rpcDestroyProxy(emittedProxy);
        }

        const rawStats = rpcGetAttr(decoderProxy, "stats");
        const stats = specExtractStats(rawStats);
        lastSpeculativeStats = stats;

        options.onProgress?.({
          type: "speculative_progress",
          stage: "complete",
          message: `Speculative decoding finished (${tokens.length} tokens, acceptance ${(stats.acceptance_rate * 100).toFixed(1)}%)`,
          emitted: stats.emitted,
          accepted: stats.accepted,
          ...(reqId !== undefined && { request_id: reqId }),
        });

        return reqId !== undefined
          ? { type: "speculative_generated", tokens, stats, request_id: reqId }
          : { type: "speculative_generated", tokens, stats };
      } finally {
        rpcDestroyProxy(decoderProxy);
      }
    } finally {
      rpcDestroyProxy(specMod);
    }
  } catch (error) {
    return reqId !== undefined
      ? { type: "error", command: request.type, message: rpcErrorText(error), request_id: reqId }
      : { type: "error", command: request.type, message: rpcErrorText(error) };
  }
}
