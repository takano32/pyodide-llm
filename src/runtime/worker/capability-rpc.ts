// worker/capability-rpc.ts (T3141.1): Unified worker capability RPC protocol and router wiring
// T3141.1.1 (LoRA, speculative decoding) and T3141.1.2 (embed/rerank, seq2seq, audio_projectors, offline ASR).

import { ASR_RPC_COMMANDS, executeAsrRpc } from "./asr.ts";
import type { AsrExecutionOptions, AsrRpcProgress, AsrRpcRequest, AsrRpcResponse } from "./asr.ts";
import { AUDIO_PROJECTOR_RPC_COMMANDS, executeAudioProjectorRpc } from "./audio-projectors.ts";
import type {
  AudioProjectorExecutionOptions,
  AudioProjectorRpcProgress,
  AudioProjectorRpcRequest,
  AudioProjectorRpcResponse,
} from "./audio-projectors.ts";
import { ENCODER_RERANKER_RPC_COMMANDS, executeEncoderRerankerRpc } from "./encoder-reranker.ts";
import type {
  EncoderRerankerExecutionOptions,
  EncoderRerankerRpcProgress,
  EncoderRerankerRpcRequest,
  EncoderRerankerRpcResponse,
} from "./encoder-reranker.ts";
import { LORA_RPC_COMMANDS, executeLoraRpc } from "./lora.ts";
import type { LoraRpcProgress, LoraRpcRequest, LoraRpcResponse } from "./lora.ts";
import { rpcErrorText, rpcIsObject, rpcIsValidRequestId } from "./rpc-helpers.ts";
import type { RpcProgressCallback, RpcPyodideLike, RpcRequestId } from "./rpc-helpers.ts";
import { SEQ2SEQ_RPC_COMMANDS, executeSeq2SeqRpc } from "./seq2seq.ts";
import type { Seq2SeqExecutionOptions, Seq2SeqRpcProgress, Seq2SeqRpcRequest, Seq2SeqRpcResponse } from "./seq2seq.ts";
import { SPECULATIVE_RPC_COMMANDS, executeSpeculativeRpc } from "./speculative.ts";
import type {
  SpeculativeExecutionOptions,
  SpeculativeRpcProgress,
  SpeculativeRpcRequest,
  SpeculativeRpcResponse,
} from "./speculative.ts";

export const CAPABILITY_RPC_COMMANDS = [
  ...LORA_RPC_COMMANDS,
  ...SPECULATIVE_RPC_COMMANDS,
  ...ENCODER_RERANKER_RPC_COMMANDS,
  ...SEQ2SEQ_RPC_COMMANDS,
  ...AUDIO_PROJECTOR_RPC_COMMANDS,
  ...ASR_RPC_COMMANDS,
] as const;

export type CapabilityRpcCommand = (typeof CAPABILITY_RPC_COMMANDS)[number];

export type CapabilityRpcRequest =
  | LoraRpcRequest
  | SpeculativeRpcRequest
  | EncoderRerankerRpcRequest
  | Seq2SeqRpcRequest
  | AudioProjectorRpcRequest
  | AsrRpcRequest;

export type CapabilityRpcProgress =
  | LoraRpcProgress
  | SpeculativeRpcProgress
  | EncoderRerankerRpcProgress
  | Seq2SeqRpcProgress
  | AudioProjectorRpcProgress
  | AsrRpcProgress;

export type CapabilityRpcUnknownError = {
  type: "error";
  command?: string;
  message: string;
  request_id?: RpcRequestId;
};

export type CapabilityRpcResponse =
  | LoraRpcResponse
  | SpeculativeRpcResponse
  | EncoderRerankerRpcResponse
  | Seq2SeqRpcResponse
  | AudioProjectorRpcResponse
  | AsrRpcResponse
  | CapabilityRpcUnknownError;

export type CapabilityRpcDispatchOptions = {
  pyodide?: RpcPyodideLike;
  signal?: AbortSignal;
  onProgress?: RpcProgressCallback<CapabilityRpcProgress>;
  draftModel?: SpeculativeExecutionOptions["draftModel"];
  targetModel?: SpeculativeExecutionOptions["targetModel"];
  controller?: EncoderRerankerExecutionOptions["controller"] &
    Seq2SeqExecutionOptions["controller"] &
    AudioProjectorExecutionOptions["controller"];
  asrModel?: AsrExecutionOptions["asrModel"];
};

const CAPABILITY_COMMAND_SET = new Set<string>(CAPABILITY_RPC_COMMANDS);

export function isCapabilityRpcCommand(value: unknown): value is CapabilityRpcCommand {
  return typeof value === "string" && CAPABILITY_COMMAND_SET.has(value);
}

export function isCapabilityRpcRequest(value: unknown): value is CapabilityRpcRequest {
  if (!rpcIsObject(value) || Array.isArray(value)) return false;
  return isCapabilityRpcCommand(Reflect.get(value, "type"));
}

/** Route a typed worker capability RPC message to the matching domain handler with uniform progress & error handling. */
export async function dispatchCapabilityRpc(
  request: CapabilityRpcRequest,
  options: CapabilityRpcDispatchOptions = {},
): Promise<CapabilityRpcResponse> {
  const rawReqId = rpcIsObject(request) ? Reflect.get(request, "request_id") : undefined;
  const reqId = rpcIsValidRequestId(rawReqId) ? rawReqId : undefined;
  try {
    if (!rpcIsObject(request) || Array.isArray(request)) {
      return { type: "error", message: "Capability RPC request must be an object." };
    }
    switch (request.type) {
      case "lora_parse_config":
      case "lora_apply":
      case "lora_clear":
      case "lora_status":
        return await executeLoraRpc(request, {
          pyodide: options.pyodide,
          signal: options.signal,
          onProgress: options.onProgress,
        });

      case "speculative_configure":
      case "speculative_generate":
      case "speculative_estimate":
      case "speculative_status":
      case "speculative_clear":
        return await executeSpeculativeRpc(request, {
          pyodide: options.pyodide,
          signal: options.signal,
          onProgress: options.onProgress,
          draftModel: options.draftModel,
          targetModel: options.targetModel,
        });

      case "embed":
      case "rerank":
        return await executeEncoderRerankerRpc(request, {
          pyodide: options.pyodide,
          signal: options.signal,
          onProgress: options.onProgress,
          controller: options.controller,
        });

      case "seq2seq_encode":
      case "seq2seq_generate":
      case "seq2seq_reset":
        return await executeSeq2SeqRpc(request, {
          pyodide: options.pyodide,
          signal: options.signal,
          onProgress: options.onProgress,
          controller: options.controller,
        });

      case "audio_projector_list":
      case "audio_projector_project":
      case "audio_codec":
        return await executeAudioProjectorRpc(request, {
          pyodide: options.pyodide,
          signal: options.signal,
          onProgress: options.onProgress,
          controller: options.controller,
        });

      case "asr_transcribe":
      case "asr_format_subtitles":
      case "asr_status":
        return await executeAsrRpc(request, {
          pyodide: options.pyodide,
          signal: options.signal,
          onProgress: options.onProgress,
          asrModel: options.asrModel,
        });

      default: {
        const rawType = Reflect.get(request, "type");
        const message = `Unknown capability RPC command: ${String(rawType)}`;
        return reqId !== undefined
          ? { type: "error", command: String(rawType), message, request_id: reqId }
          : { type: "error", command: String(rawType), message };
      }
    }
  } catch (error) {
    const message = rpcErrorText(error);
    return reqId !== undefined ? { type: "error", message, request_id: reqId } : { type: "error", message };
  }
}
