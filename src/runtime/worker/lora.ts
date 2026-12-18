// worker/lora.ts (T3141.1.1): Typed RPC protocol, state management, and Pyodide execution handlers
// wiring `src/python/convert/lora.py` (PEFT safetensors / GGUF LoRA & DoRA adapters) into the worker.

import {
  resolveDefaultRpcRuntime,
  rpcAssertPositiveInt,
  rpcCallKwargs,
  rpcCallMethod,
  rpcCheckAborted,
  rpcDestroyProxy,
  rpcErrorText,
  rpcGetAttr,
  rpcIsObject,
  rpcReadBoolean,
  rpcReadNumber,
  rpcReadString,
  rpcReadStringArray,
  rpcToJsValue,
  rpcToPlainObject,
  type RpcExecutionOptions,
  type RpcPyodideLike,
  type RpcRequestId,
} from "./rpc-helpers.ts";

export const LORA_RPC_COMMANDS = ["lora_parse_config", "lora_apply", "lora_clear", "lora_status"] as const;
export const LORA_ADAPTER_FORMATS = ["safetensors", "gguf"] as const;
export const LORA_QUANT_DTYPES = ["float32", "int8", "q8_0", "int6", "q6", "ternary", "t2"] as const;

export type LoraRpcCommand = (typeof LORA_RPC_COMMANDS)[number];
export type LoraAdapterFormat = (typeof LORA_ADAPTER_FORMATS)[number];
export type LoraQuantDtype = (typeof LORA_QUANT_DTYPES)[number];

export type LoraConfigSummary = {
  r: number;
  lora_alpha: number;
  target_modules: string[];
  bias: string;
  fan_in_fan_out: boolean;
  use_rslora: boolean;
  use_dora: boolean;
  scaling: number;
};

export type ActiveLoraState = {
  sourceLabel: string;
  format: LoraAdapterFormat;
  config: LoraConfigSummary | null;
  mergedTensors: string[];
  quantDtype: LoraQuantDtype;
  scale: number;
};

export type LoraParseConfigRequest = {
  type: "lora_parse_config";
  request_id?: RpcRequestId;
  config: string | Record<string, unknown>;
};

export type LoraApplyRequest = {
  type: "lora_apply";
  request_id?: RpcRequestId;
  source_label: string;
  format: LoraAdapterFormat;
  adapter_bytes: Uint8Array;
  base_weights: Record<string, unknown>;
  config?: string | Record<string, unknown>;
  scale?: number;
  quant_dtype?: LoraQuantDtype;
};

export type LoraClearRequest = {
  type: "lora_clear";
  request_id?: RpcRequestId;
};

export type LoraStatusRequest = {
  type: "lora_status";
  request_id?: RpcRequestId;
};

export type LoraRpcRequest =
  | LoraParseConfigRequest
  | LoraApplyRequest
  | LoraClearRequest
  | LoraStatusRequest;

export type LoraRpcProgress = {
  type: "lora_progress";
  stage: "parsing" | "merging" | "quantizing" | "ready";
  progress: number;
  message: string;
  request_id?: RpcRequestId;
};

export type LoraConfigParsedResponse = {
  type: "lora_config";
  config: LoraConfigSummary;
  request_id?: RpcRequestId;
};

export type LoraAppliedResponse = {
  type: "lora_applied";
  adapter: ActiveLoraState;
  merged_count: number;
  quantized_count: number;
  request_id?: RpcRequestId;
};

export type LoraClearedResponse = {
  type: "lora_cleared";
  cleared: boolean;
  request_id?: RpcRequestId;
};

export type LoraStatusResponse = {
  type: "lora_status";
  active: boolean;
  adapter: ActiveLoraState | null;
  request_id?: RpcRequestId;
};

export type LoraRpcError = {
  type: "error";
  command: LoraRpcCommand;
  message: string;
  request_id?: RpcRequestId;
};

export type LoraRpcResponse =
  | LoraConfigParsedResponse
  | LoraAppliedResponse
  | LoraClearedResponse
  | LoraStatusResponse
  | LoraRpcError;

let activeLoraAdapter: ActiveLoraState | null = null;

export const activeLoraAdapterNow = (): ActiveLoraState | null =>
  activeLoraAdapter
    ? {
        ...activeLoraAdapter,
        config: activeLoraAdapter.config
          ? { ...activeLoraAdapter.config, target_modules: [...activeLoraAdapter.config.target_modules] }
          : null,
        mergedTensors: [...activeLoraAdapter.mergedTensors],
      }
    : null;

export function clearActiveLoraAdapter(): boolean {
  const hadAdapter = activeLoraAdapter !== null;
  activeLoraAdapter = null;
  return hadAdapter;
}

export function buildLoraParseConfigRequest(options: Omit<LoraParseConfigRequest, "type">): LoraParseConfigRequest {
  if (typeof options.config === "string") {
    if (!options.config.trim()) {
      throw new Error("buildLoraParseConfigRequest requires a non-empty JSON config string.");
    }
  } else if (!rpcIsObject(options.config) || Array.isArray(options.config)) {
    throw new Error("buildLoraParseConfigRequest requires a JSON string or config object.");
  }
  return { type: "lora_parse_config", ...options };
}

export function buildLoraApplyRequest(options: Omit<LoraApplyRequest, "type">): LoraApplyRequest {
  if (typeof options.source_label !== "string" || !options.source_label.trim()) {
    throw new Error("buildLoraApplyRequest requires a non-empty source_label.");
  }
  if (!LORA_ADAPTER_FORMATS.includes(options.format)) {
    throw new Error(`Unsupported LoRA adapter format: ${String(options.format)}`);
  }
  if (!(options.adapter_bytes instanceof Uint8Array) || options.adapter_bytes.byteLength === 0) {
    throw new Error("buildLoraApplyRequest requires non-empty adapter_bytes Uint8Array.");
  }
  if (!rpcIsObject(options.base_weights) || Array.isArray(options.base_weights)) {
    throw new Error("buildLoraApplyRequest requires a base_weights map.");
  }
  if (options.format === "safetensors" && options.config === undefined) {
    throw new Error("buildLoraApplyRequest requires config for safetensors LoRA adapters.");
  }
  if (options.scale !== undefined && (!Number.isFinite(options.scale) || options.scale <= 0)) {
    throw new Error(`Invalid LoRA scale: ${String(options.scale)}`);
  }
  if (options.quant_dtype !== undefined && !LORA_QUANT_DTYPES.includes(options.quant_dtype)) {
    throw new Error(`Unsupported LoRA quant_dtype: ${String(options.quant_dtype)}`);
  }
  return { type: "lora_apply", ...options };
}

export function buildLoraClearRequest(request_id?: RpcRequestId): LoraClearRequest {
  return request_id !== undefined ? { type: "lora_clear", request_id } : { type: "lora_clear" };
}

export function buildLoraStatusRequest(request_id?: RpcRequestId): LoraStatusRequest {
  return request_id !== undefined ? { type: "lora_status", request_id } : { type: "lora_status" };
}

export function isLoraRpcResponse(value: unknown): value is LoraRpcResponse {
  if (!rpcIsObject(value)) return false;
  const kind = Reflect.get(value, "type");
  if (kind === "lora_config") return rpcIsObject(Reflect.get(value, "config"));
  if (kind === "lora_applied") {
    return (
      rpcIsObject(Reflect.get(value, "adapter")) &&
      typeof Reflect.get(value, "merged_count") === "number" &&
      typeof Reflect.get(value, "quantized_count") === "number"
    );
  }
  if (kind === "lora_cleared") return typeof Reflect.get(value, "cleared") === "boolean";
  if (kind === "lora_status") return typeof Reflect.get(value, "active") === "boolean";
  if (kind === "error") {
    const cmd = Reflect.get(value, "command");
    return (
      typeof cmd === "string" &&
      LORA_RPC_COMMANDS.some((entry) => entry === cmd) &&
      typeof Reflect.get(value, "message") === "string"
    );
  }
  return false;
}

function loraResolveRuntime(provided?: RpcPyodideLike): RpcPyodideLike {
  const runtime = provided ?? resolveDefaultRpcRuntime();
  if (!runtime) {
    throw new Error("Pyodide runtime is not ready for LoRA RPC.");
  }
  return runtime;
}

function loraExtractConfigSummary(loraMod: unknown, rawCfg: unknown): LoraConfigSummary {
  const plain = rpcToPlainObject(rawCfg);
  const r = plain ? rpcReadNumber(plain, "r", 0) : Number(rpcGetAttr(rawCfg, "r") ?? 0);
  rpcAssertPositiveInt(r, "LoRA rank r");
  const loraAlpha = plain ? rpcReadNumber(plain, "lora_alpha", 0) : Number(rpcGetAttr(rawCfg, "lora_alpha") ?? 0);
  if (!Number.isFinite(loraAlpha) || loraAlpha <= 0) {
    throw new Error(`Invalid LoRA lora_alpha: ${String(loraAlpha)}`);
  }
  const useRslora = plain
    ? rpcReadBoolean(plain, "use_rslora", false)
    : Boolean(rpcGetAttr(rawCfg, "use_rslora"));
  const useDora = plain ? rpcReadBoolean(plain, "use_dora", false) : Boolean(rpcGetAttr(rawCfg, "use_dora"));
  const fanInFanOut = plain
    ? rpcReadBoolean(plain, "fan_in_fan_out", false)
    : Boolean(rpcGetAttr(rawCfg, "fan_in_fan_out"));
  const bias = plain ? rpcReadString(plain, "bias", "none") : String(rpcGetAttr(rawCfg, "bias") ?? "none");
  const targetModules = rpcReadStringArray(plain ? Reflect.get(plain, "target_modules") : rpcGetAttr(rawCfg, "target_modules"));
  const scalingVal = rpcCallKwargs(loraMod, "lora_scaling", [r, loraAlpha], { use_rslora: useRslora });
  const scaling = typeof scalingVal === "number" && Number.isFinite(scalingVal) ? scalingVal : loraAlpha / r;
  return {
    r,
    lora_alpha: loraAlpha,
    target_modules: targetModules,
    bias,
    fan_in_fan_out: fanInFanOut,
    use_rslora: useRslora,
    use_dora: useDora,
    scaling,
  };
}

/** Execute a typed LoRA RPC command against Python `convert/lora.py`. */
export async function executeLoraRpc(
  request: LoraRpcRequest,
  options: RpcExecutionOptions<LoraRpcProgress> = {},
): Promise<LoraRpcResponse> {
  const reqId = request.request_id;
  try {
    rpcCheckAborted(options.signal, `LoRA RPC (${request.type})`);

    if (request.type === "lora_clear") {
      const cleared = clearActiveLoraAdapter();
      return reqId !== undefined ? { type: "lora_cleared", cleared, request_id: reqId } : { type: "lora_cleared", cleared };
    }

    if (request.type === "lora_status") {
      const current = activeLoraAdapterNow();
      return reqId !== undefined
        ? { type: "lora_status", active: current !== null, adapter: current, request_id: reqId }
        : { type: "lora_status", active: current !== null, adapter: current };
    }

    const runtime = loraResolveRuntime(options.pyodide);
    const loraMod = runtime.pyimport("convert.lora");
    try {
      if (request.type === "lora_parse_config") {
        const validated = buildLoraParseConfigRequest({ config: request.config, request_id: reqId });
        const configInput = typeof validated.config === "string" ? validated.config : JSON.stringify(validated.config);
        const parsedProxy = rpcCallMethod(loraMod, "parse_adapter_config", [configInput]);
        try {
          const summary = loraExtractConfigSummary(loraMod, parsedProxy);
          return reqId !== undefined
            ? { type: "lora_config", config: summary, request_id: reqId }
            : { type: "lora_config", config: summary };
        } finally {
          rpcDestroyProxy(parsedProxy);
        }
      }

      const validated = buildLoraApplyRequest({
        source_label: request.source_label,
        format: request.format,
        adapter_bytes: request.adapter_bytes,
        base_weights: request.base_weights,
        config: request.config,
        scale: request.scale,
        quant_dtype: request.quant_dtype,
        request_id: reqId,
      });

      const scale = validated.scale ?? 1.0;
      const quantDtype: LoraQuantDtype = validated.quant_dtype ?? "float32";
      let parsedCfgProxy: unknown = null;
      let summary: LoraConfigSummary | null = null;
      let mergedProxy: unknown = null;

      try {
        if (validated.config !== undefined) {
          options.onProgress?.({
            type: "lora_progress",
            stage: "parsing",
            progress: 0.15,
            message: `Parsing LoRA adapter config (${validated.source_label})`,
            ...(reqId !== undefined && { request_id: reqId }),
          });
          const configInput =
            typeof validated.config === "string" ? validated.config : JSON.stringify(validated.config);
          parsedCfgProxy = rpcCallMethod(loraMod, "parse_adapter_config", [configInput]);
          summary = loraExtractConfigSummary(loraMod, parsedCfgProxy);
        }

        rpcCheckAborted(options.signal, "LoRA merge");
        options.onProgress?.({
          type: "lora_progress",
          stage: "merging",
          progress: 0.5,
          message: `Merging ${validated.format} LoRA adapter (${validated.source_label})`,
          ...(reqId !== undefined && { request_id: reqId }),
        });

        if (validated.format === "gguf") {
          mergedProxy = rpcCallKwargs(
            loraMod,
            "merge_gguf_lora_weights",
            [validated.base_weights, validated.adapter_bytes],
            { scale, ...(parsedCfgProxy !== null && { config: parsedCfgProxy }) },
          );
        } else {
          mergedProxy = rpcCallMethod(loraMod, "merge_lora_weights", [
            validated.base_weights,
            validated.adapter_bytes,
            parsedCfgProxy,
          ]);
        }

        const mergedPlain = rpcToPlainObject(mergedProxy);
        const mergedKeys = mergedPlain ? Object.keys(mergedPlain) : [];
        let quantizedCount = 0;

        if (quantDtype !== "float32" && mergedPlain && mergedKeys.length > 0) {
          rpcCheckAborted(options.signal, "LoRA re-quantization");
          options.onProgress?.({
            type: "lora_progress",
            stage: "quantizing",
            progress: 0.8,
            message: `Re-quantizing ${mergedKeys.length} merged tensors to ${quantDtype}`,
            ...(reqId !== undefined && { request_id: reqId }),
          });
          for (const tensorName of mergedKeys) {
            const weight = Reflect.get(mergedPlain, tensorName);
            const quantRes = rpcCallKwargs(loraMod, "quantize_merged_weight", [weight], { dtype: quantDtype });
            try {
              void rpcToJsValue(quantRes);
              quantizedCount += 1;
            } finally {
              rpcDestroyProxy(quantRes);
            }
          }
        }

        activeLoraAdapter = {
          sourceLabel: validated.source_label,
          format: validated.format,
          config: summary,
          mergedTensors: mergedKeys,
          quantDtype,
          scale,
        };

        options.onProgress?.({
          type: "lora_progress",
          stage: "ready",
          progress: 1.0,
          message: `LoRA adapter ready (${mergedKeys.length} tensors)`,
          ...(reqId !== undefined && { request_id: reqId }),
        });

        const adapterSnapshot = activeLoraAdapterNow();
        if (!adapterSnapshot) {
          throw new Error("Active LoRA adapter state unexpectedly cleared.");
        }
        return reqId !== undefined
          ? {
              type: "lora_applied",
              adapter: adapterSnapshot,
              merged_count: mergedKeys.length,
              quantized_count: quantizedCount,
              request_id: reqId,
            }
          : {
              type: "lora_applied",
              adapter: adapterSnapshot,
              merged_count: mergedKeys.length,
              quantized_count: quantizedCount,
            };
      } finally {
        rpcDestroyProxy(mergedProxy);
        rpcDestroyProxy(parsedCfgProxy);
      }
    } finally {
      rpcDestroyProxy(loraMod);
    }
  } catch (error) {
    return reqId !== undefined
      ? { type: "error", command: request.type, message: rpcErrorText(error), request_id: reqId }
      : { type: "error", command: request.type, message: rpcErrorText(error) };
  }
}
