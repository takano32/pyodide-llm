// worker/seq2seq.ts (T3141.1.2): Typed RPC protocol and Pyodide execution handlers
// wiring `engine/seq2seq.py` & `engine/worker_rpc.py` (`encode_seq2seq`, `generate_seq2seq`, `reset_seq2seq_caches`).

import {
  resolveDefaultRpcRuntime,
  rpcAssertPositiveInt,
  rpcCallKwargs,
  rpcCallMethod,
  rpcCheckAborted,
  rpcDestroyProxy,
  rpcErrorText,
  rpcIsObject,
  rpcReadBoolean,
  rpcReadNumber,
  rpcReadNumberArray,
  rpcToJsValue,
  rpcToPlainObject,
  type RpcExecutionOptions,
  type RpcPyodideLike,
  type RpcRequestId,
} from "./rpc-helpers.ts";

export const SEQ2SEQ_RPC_COMMANDS = ["seq2seq_encode", "seq2seq_generate", "seq2seq_reset"] as const;
export type Seq2SeqRpcCommand = (typeof SEQ2SEQ_RPC_COMMANDS)[number];

export type Seq2SeqEncodeRequest = {
  type: "seq2seq_encode";
  request_id?: RpcRequestId;
  input_ids: readonly number[];
};

export type Seq2SeqGenerateRequest = {
  type: "seq2seq_generate";
  request_id?: RpcRequestId;
  input_ids?: readonly number[];
  max_tokens?: number;
  lang?: string;
  forced_bos_token_id?: number;
  reuse_cross_cache?: boolean;
};

export type Seq2SeqResetRequest = {
  type: "seq2seq_reset";
  request_id?: RpcRequestId;
};

export type Seq2SeqRpcRequest = Seq2SeqEncodeRequest | Seq2SeqGenerateRequest | Seq2SeqResetRequest;

export type Seq2SeqRpcProgress = {
  type: "seq2seq_progress";
  stage: "encoding" | "decoding" | "complete";
  message: string;
  request_id?: RpcRequestId;
};

export type Seq2SeqEncodedResponse = {
  type: "seq2seq_encoded";
  input_length: number;
  has_cross_cache: boolean;
  request_id?: RpcRequestId;
};

export type Seq2SeqGeneratedResponse = {
  type: "seq2seq_generated";
  token_ids: number[];
  forced_bos_token_id: number | null;
  reused_cross_cache: boolean;
  request_id?: RpcRequestId;
};

export type Seq2SeqResetResponse = {
  type: "seq2seq_reset_done";
  reset: boolean;
  request_id?: RpcRequestId;
};

export type Seq2SeqRpcError = {
  type: "error";
  command: Seq2SeqRpcCommand;
  message: string;
  request_id?: RpcRequestId;
};

export type Seq2SeqRpcResponse =
  | Seq2SeqEncodedResponse
  | Seq2SeqGeneratedResponse
  | Seq2SeqResetResponse
  | Seq2SeqRpcError;

export type Seq2SeqExecutionOptions = RpcExecutionOptions<Seq2SeqRpcProgress> & {
  controller?: unknown;
};

function s2sValidateTokenIds(ids: readonly number[], label: string): void {
  if (!Array.isArray(ids) || ids.length === 0) {
    throw new Error(`${label} must be a non-empty array of non-negative integers.`);
  }
  for (const id of ids) {
    if (!Number.isInteger(id) || id < 0) {
      throw new Error(`Invalid token id in ${label}: ${String(id)}`);
    }
  }
}

export function buildSeq2SeqEncodeRequest(options: Omit<Seq2SeqEncodeRequest, "type">): Seq2SeqEncodeRequest {
  s2sValidateTokenIds(options.input_ids, "input_ids");
  return { type: "seq2seq_encode", ...options };
}

export function buildSeq2SeqGenerateRequest(options: Omit<Seq2SeqGenerateRequest, "type">): Seq2SeqGenerateRequest {
  const hasInput = options.input_ids !== undefined;
  const reuse = options.reuse_cross_cache === true;
  if (!hasInput && !reuse) {
    throw new Error("buildSeq2SeqGenerateRequest requires input_ids or reuse_cross_cache=true.");
  }
  if (options.input_ids !== undefined) {
    s2sValidateTokenIds(options.input_ids, "input_ids");
  }
  if (options.max_tokens !== undefined) {
    rpcAssertPositiveInt(options.max_tokens, "max_tokens");
  }
  if (options.forced_bos_token_id !== undefined && (!Number.isInteger(options.forced_bos_token_id) || options.forced_bos_token_id < 0)) {
    throw new Error(`Invalid forced_bos_token_id: ${String(options.forced_bos_token_id)}`);
  }
  return { type: "seq2seq_generate", ...options };
}

export function buildSeq2SeqResetRequest(request_id?: RpcRequestId): Seq2SeqResetRequest {
  return request_id !== undefined ? { type: "seq2seq_reset", request_id } : { type: "seq2seq_reset" };
}

export function isSeq2SeqRpcResponse(value: unknown): value is Seq2SeqRpcResponse {
  if (!rpcIsObject(value)) return false;
  const kind = Reflect.get(value, "type");
  if (kind === "seq2seq_encoded") {
    return (
      typeof Reflect.get(value, "input_length") === "number" &&
      typeof Reflect.get(value, "has_cross_cache") === "boolean"
    );
  }
  if (kind === "seq2seq_generated") {
    return Array.isArray(Reflect.get(value, "token_ids")) && typeof Reflect.get(value, "reused_cross_cache") === "boolean";
  }
  if (kind === "seq2seq_reset_done") return typeof Reflect.get(value, "reset") === "boolean";
  if (kind === "error") {
    const cmd = Reflect.get(value, "command");
    return (
      typeof cmd === "string" &&
      SEQ2SEQ_RPC_COMMANDS.some((entry) => entry === cmd) &&
      typeof Reflect.get(value, "message") === "string"
    );
  }
  return false;
}

function s2sResolveRuntime(provided?: RpcPyodideLike): RpcPyodideLike {
  const runtime = provided ?? resolveDefaultRpcRuntime();
  if (!runtime) {
    throw new Error("Pyodide runtime is not ready for seq2seq RPC.");
  }
  return runtime;
}

/** Execute a typed Seq2Seq RPC command against Python `engine.worker_rpc.WorkerRpcController`. */
export async function executeSeq2SeqRpc(
  request: Seq2SeqRpcRequest,
  options: Seq2SeqExecutionOptions = {},
): Promise<Seq2SeqRpcResponse> {
  const reqId = request.request_id;
  let ownedModule: unknown = null;
  let ownedController: unknown = null;
  try {
    rpcCheckAborted(options.signal, `Seq2Seq RPC (${request.type})`);

    let controller = options.controller;
    if (!controller) {
      const runtime = s2sResolveRuntime(options.pyodide);
      ownedModule = runtime.pyimport("engine.worker_rpc");
      ownedController = rpcCallMethod(ownedModule, "WorkerRpcController", []);
      controller = ownedController;
    }

    if (request.type === "seq2seq_reset") {
      rpcCallMethod(controller, "reset_seq2seq_caches", []);
      return reqId !== undefined
        ? { type: "seq2seq_reset_done", reset: true, request_id: reqId }
        : { type: "seq2seq_reset_done", reset: true };
    }

    if (request.type === "seq2seq_encode") {
      const validated = buildSeq2SeqEncodeRequest({ input_ids: request.input_ids, request_id: reqId });
      options.onProgress?.({
        type: "seq2seq_progress",
        stage: "encoding",
        message: `Encoding ${validated.input_ids.length} seq2seq source tokens`,
        ...(reqId !== undefined && { request_id: reqId }),
      });
      const encodedProxy = rpcCallMethod(controller, "encode_seq2seq", [validated.input_ids]);
      try {
        const tuple = rpcToJsValue(encodedProxy);
        const hasCache = Array.isArray(tuple) ? tuple[1] !== null && tuple[1] !== undefined : tuple !== null && tuple !== undefined;
        options.onProgress?.({
          type: "seq2seq_progress",
          stage: "complete",
          message: "Seq2seq encoder cross-attention cache populated",
          ...(reqId !== undefined && { request_id: reqId }),
        });
        return reqId !== undefined
          ? { type: "seq2seq_encoded", input_length: validated.input_ids.length, has_cross_cache: hasCache, request_id: reqId }
          : { type: "seq2seq_encoded", input_length: validated.input_ids.length, has_cross_cache: hasCache };
      } finally {
        rpcDestroyProxy(encodedProxy);
      }
    }

    const validated = buildSeq2SeqGenerateRequest({
      input_ids: request.input_ids,
      max_tokens: request.max_tokens,
      lang: request.lang,
      forced_bos_token_id: request.forced_bos_token_id,
      reuse_cross_cache: request.reuse_cross_cache,
      request_id: reqId,
    });
    const maxTokens = validated.max_tokens ?? 32;
    options.onProgress?.({
      type: "seq2seq_progress",
      stage: "decoding",
      message: `Decoding seq2seq sequence (max_tokens=${maxTokens})`,
      ...(reqId !== undefined && { request_id: reqId }),
    });

    const resultProxy = rpcCallKwargs(controller, "generate_seq2seq", [validated.input_ids ?? null], {
      max_tokens: maxTokens,
      ...(validated.lang !== undefined && { lang: validated.lang }),
      ...(validated.forced_bos_token_id !== undefined && { forced_bos_token_id: validated.forced_bos_token_id }),
      reuse_cross_cache: validated.reuse_cross_cache === true,
    });
    try {
      const plain = rpcToPlainObject(resultProxy);
      if (!plain) {
        throw new Error("Seq2Seq generate_seq2seq returned invalid payload.");
      }
      const tokenIds = rpcReadNumberArray(Reflect.get(plain, "token_ids"));
      const rawBos = Reflect.get(plain, "forced_bos_token_id");
      const forcedBos = typeof rawBos === "number" && Number.isInteger(rawBos) ? rawBos : null;
      const reused = rpcReadBoolean(plain, "reused_cross_cache", validated.reuse_cross_cache === true);
      const count = rpcReadNumber(plain, "count", tokenIds.length);
      options.onProgress?.({
        type: "seq2seq_progress",
        stage: "complete",
        message: `Generated ${count} seq2seq tokens`,
        ...(reqId !== undefined && { request_id: reqId }),
      });
      return reqId !== undefined
        ? {
            type: "seq2seq_generated",
            token_ids: tokenIds,
            forced_bos_token_id: forcedBos,
            reused_cross_cache: reused,
            request_id: reqId,
          }
        : {
            type: "seq2seq_generated",
            token_ids: tokenIds,
            forced_bos_token_id: forcedBos,
            reused_cross_cache: reused,
          };
    } finally {
      rpcDestroyProxy(resultProxy);
    }
  } catch (error) {
    return reqId !== undefined
      ? { type: "error", command: request.type, message: rpcErrorText(error), request_id: reqId }
      : { type: "error", command: request.type, message: rpcErrorText(error) };
  } finally {
    rpcDestroyProxy(ownedController);
    rpcDestroyProxy(ownedModule);
  }
}
