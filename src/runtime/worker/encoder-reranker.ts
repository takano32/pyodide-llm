// worker/encoder-reranker.ts (T3092, T3141.1.2): Typed RPC contract, payload builders,
// and execution handlers for Python `engine/worker_rpc.py` `embed` (encoder.py) and `rerank` (reranker.py).

import {
  resolveDefaultRpcRuntime,
  rpcCallMethod,
  rpcCheckAborted,
  rpcDestroyProxy,
  rpcErrorText,
  rpcIsObject,
  rpcToPlainObject,
  type RpcExecutionOptions,
  type RpcPyodideLike,
  type RpcRequestId,
} from "./rpc-helpers.ts";

export const ENCODER_RERANKER_RPC_COMMANDS = ["embed", "rerank"] as const;
export const ENCODER_POOLING_MODES = ["cls", "mean", "last_token"] as const;
export const RERANK_RPC_MODES = ["auto", "cross_encoder", "qwen3", "cosine", "lexical"] as const;

export type EncoderRerankerRpcCommand = (typeof ENCODER_RERANKER_RPC_COMMANDS)[number];
export type EncoderPoolingMode = (typeof ENCODER_POOLING_MODES)[number];
export type RerankRpcMode = (typeof RERANK_RPC_MODES)[number];

export type EmbedRpcRequest = {
  type: "embed";
  request_id?: string | number;
  texts?: readonly string[];
  input_ids?: readonly number[] | readonly (readonly number[])[];
  attention_mask?: readonly number[] | readonly (readonly number[])[];
  token_type_ids?: readonly number[] | readonly (readonly number[])[];
  pooling?: EncoderPoolingMode;
  normalize?: boolean;
};

export type EmbedRpcResponse = {
  type: "embeddings";
  epoch: number;
  embeddings: number[][];
  dim: number;
  count: number;
  pooling: EncoderPoolingMode;
  normalized: boolean;
  request_id?: string | number;
};

export type RerankRpcRequest = {
  type: "rerank";
  request_id?: string | number;
  mode?: RerankRpcMode;
  query?: string;
  documents?: readonly string[];
  pair_input_ids?: readonly (readonly number[])[];
  attention_mask?: readonly (readonly number[])[];
  token_type_ids?: readonly (readonly number[])[];
  logits?: readonly (readonly number[])[];
  query_embedding?: readonly number[];
  document_embeddings?: readonly (readonly number[])[];
  top_k?: number;
  apply_sigmoid?: boolean;
};

export type RerankRpcItem = {
  index: number;
  score: number;
  text?: string;
  logit?: number;
};

export type RerankRpcResponse = {
  type: "rerank_results";
  epoch: number;
  results: RerankRpcItem[];
  count: number;
  request_id?: string | number;
};

export type EncoderRerankerRpcError = {
  type: "error";
  message: string;
  request_id?: string | number;
};

export type EncoderRerankerRpcRequest = EmbedRpcRequest | RerankRpcRequest;
export type EncoderRerankerRpcResponse = EmbedRpcResponse | RerankRpcResponse | EncoderRerankerRpcError;

export type EncoderRerankerRpcProgress = {
  type: "encoder_reranker_progress";
  command: EncoderRerankerRpcCommand;
  stage: "validating" | "dispatching" | "complete";
  message: string;
  request_id?: RpcRequestId;
};

export type EncoderRerankerExecutionOptions = RpcExecutionOptions<EncoderRerankerRpcProgress> & {
  controller?: unknown;
};

/** Build a validated `embed` RPC request payload for `WorkerRpcController.dispatch()`. */
export function buildEmbedRpcRequest(options: Omit<EmbedRpcRequest, "type">): EmbedRpcRequest {
  const hasTexts = Array.isArray(options.texts) && options.texts.length > 0;
  const hasIds = Array.isArray(options.input_ids) && options.input_ids.length > 0;
  if (!hasTexts && !hasIds) {
    throw new Error("buildEmbedRpcRequest requires non-empty texts or input_ids.");
  }
  if (options.pooling !== undefined && !ENCODER_POOLING_MODES.includes(options.pooling)) {
    throw new Error(`Unsupported pooling mode: ${String(options.pooling)}`);
  }
  return { type: "embed", ...options };
}

/** Build a validated `rerank` RPC request payload for `WorkerRpcController.dispatch()`. */
export function buildRerankRpcRequest(options: Omit<RerankRpcRequest, "type">): RerankRpcRequest {
  const hasInput =
    options.documents !== undefined ||
    options.pair_input_ids !== undefined ||
    options.logits !== undefined ||
    options.query_embedding !== undefined;
  if (!hasInput) {
    throw new Error("buildRerankRpcRequest requires documents, pair_input_ids, logits, or query_embedding.");
  }
  if (options.top_k !== undefined && (!Number.isInteger(options.top_k) || options.top_k < 0)) {
    throw new Error(`Invalid top_k: ${String(options.top_k)}`);
  }
  if (options.mode !== undefined && !RERANK_RPC_MODES.includes(options.mode)) {
    throw new Error(`Unsupported rerank mode: ${String(options.mode)}`);
  }
  return { type: "rerank", ...options };
}

/** Runtime type guard for `embeddings` responses emitted by `WorkerRpcController`. */
export function isEmbedRpcResponse(value: unknown): value is EmbedRpcResponse {
  if (!value || typeof value !== "object") return false;
  return (
    Reflect.get(value, "type") === "embeddings" &&
    typeof Reflect.get(value, "epoch") === "number" &&
    typeof Reflect.get(value, "dim") === "number" &&
    typeof Reflect.get(value, "count") === "number" &&
    Array.isArray(Reflect.get(value, "embeddings"))
  );
}

/** Runtime type guard for `rerank_results` responses emitted by `WorkerRpcController`. */
export function isRerankRpcResponse(value: unknown): value is RerankRpcResponse {
  if (!value || typeof value !== "object") return false;
  return (
    Reflect.get(value, "type") === "rerank_results" &&
    typeof Reflect.get(value, "epoch") === "number" &&
    typeof Reflect.get(value, "count") === "number" &&
    Array.isArray(Reflect.get(value, "results"))
  );
}

function encResolveRuntime(provided?: RpcPyodideLike): RpcPyodideLike {
  const runtime = provided ?? resolveDefaultRpcRuntime();
  if (!runtime) {
    throw new Error("Pyodide runtime is not ready for encoder/reranker RPC.");
  }
  return runtime;
}

/** T3141.1.2: Execute `embed` or `rerank` RPC via Python `engine.worker_rpc.WorkerRpcController.dispatch()`. */
export async function executeEncoderRerankerRpc(
  request: EncoderRerankerRpcRequest,
  options: EncoderRerankerExecutionOptions = {},
): Promise<EncoderRerankerRpcResponse> {
  const reqId = request.request_id;
  try {
    rpcCheckAborted(options.signal, `Encoder/Reranker RPC (${request.type})`);
    options.onProgress?.({
      type: "encoder_reranker_progress",
      command: request.type,
      stage: "validating",
      message: `Validating ${request.type} RPC request`,
      ...(reqId !== undefined && { request_id: reqId }),
    });

    const payload: EncoderRerankerRpcRequest =
      request.type === "embed"
        ? buildEmbedRpcRequest({
            request_id: request.request_id,
            texts: request.texts,
            input_ids: request.input_ids,
            attention_mask: request.attention_mask,
            token_type_ids: request.token_type_ids,
            pooling: request.pooling,
            normalize: request.normalize,
          })
        : buildRerankRpcRequest({
            request_id: request.request_id,
            mode: request.mode,
            query: request.query,
            documents: request.documents,
            pair_input_ids: request.pair_input_ids,
            attention_mask: request.attention_mask,
            token_type_ids: request.token_type_ids,
            logits: request.logits,
            query_embedding: request.query_embedding,
            document_embeddings: request.document_embeddings,
            top_k: request.top_k,
            apply_sigmoid: request.apply_sigmoid,
          });

    rpcCheckAborted(options.signal, `Encoder/Reranker dispatch (${request.type})`);
    options.onProgress?.({
      type: "encoder_reranker_progress",
      command: request.type,
      stage: "dispatching",
      message: `Dispatching ${request.type} to engine.worker_rpc`,
      ...(reqId !== undefined && { request_id: reqId }),
    });

    let ownedModule: unknown = null;
    let ownedController: unknown = null;
    let pyPayload: unknown = null;
    let rawResp: unknown = null;
    try {
      let controller = options.controller;
      const runtime = controller ? options.pyodide : encResolveRuntime(options.pyodide);
      if (!controller) {
        if (!runtime) throw new Error("Pyodide runtime is not ready for encoder/reranker RPC.");
        ownedModule = runtime.pyimport("engine.worker_rpc");
        ownedController = rpcCallMethod(ownedModule, "WorkerRpcController", []);
        controller = ownedController;
      }
      const arg = runtime?.toPy ? (pyPayload = runtime.toPy(payload)) : payload;
      rawResp = rpcCallMethod(controller, "dispatch", [arg]);
      const plain = rpcToPlainObject(rawResp);
      if (!plain) {
        throw new Error(`Invalid ${request.type} RPC response from Python worker_rpc.`);
      }
      if (Reflect.get(plain, "type") === "error") {
        const msg = Reflect.get(plain, "message");
        const message = typeof msg === "string" && msg.length > 0 ? msg : `${request.type} RPC failed.`;
        return reqId !== undefined ? { type: "error", message, request_id: reqId } : { type: "error", message };
      }

      if (request.type === "embed" && isEmbedRpcResponse(plain)) {
        options.onProgress?.({
          type: "encoder_reranker_progress",
          command: "embed",
          stage: "complete",
          message: `Computed ${plain.count} embeddings (dim=${plain.dim})`,
          ...(reqId !== undefined && { request_id: reqId }),
        });
        return plain;
      }
      if (request.type === "rerank" && isRerankRpcResponse(plain)) {
        options.onProgress?.({
          type: "encoder_reranker_progress",
          command: "rerank",
          stage: "complete",
          message: `Ranked ${plain.count} candidates`,
          ...(reqId !== undefined && { request_id: reqId }),
        });
        return plain;
      }
      const kind = rpcIsObject(plain) ? String(Reflect.get(plain, "type")) : typeof plain;
      throw new Error(`Unexpected ${request.type} RPC response type: ${kind}`);
    } finally {
      rpcDestroyProxy(rawResp);
      rpcDestroyProxy(pyPayload);
      rpcDestroyProxy(ownedController);
      rpcDestroyProxy(ownedModule);
    }
  } catch (error) {
    return reqId !== undefined
      ? { type: "error", message: rpcErrorText(error), request_id: reqId }
      : { type: "error", message: rpcErrorText(error) };
  }
}
