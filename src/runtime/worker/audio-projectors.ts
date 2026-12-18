// worker/audio-projectors.ts (T3141.1.2): Typed RPC protocol and Pyodide execution handlers
// wiring `engine/audio_projectors.py` and `engine/worker_rpc.py` (`project_audio_for_generate`, `audio_codec`).

import {
  resolveDefaultRpcRuntime,
  rpcAssertPositiveInt,
  rpcCallKwargs,
  rpcCallMethod,
  rpcCheckAborted,
  rpcDestroyProxy,
  rpcErrorText,
  rpcIsObject,
  rpcReadStringArray,
  rpcToJsValue,
  rpcToPlainObject,
  type RpcExecutionOptions,
  type RpcPyodideLike,
  type RpcRequestId,
} from "./rpc-helpers.ts";

export const AUDIO_PROJECTOR_RPC_COMMANDS = [
  "audio_projector_list",
  "audio_projector_project",
  "audio_codec",
] as const;

export const AUDIO_CODEC_ACTIONS = ["list", "spec", "align", "decode"] as const;

export type AudioProjectorRpcCommand = (typeof AUDIO_PROJECTOR_RPC_COMMANDS)[number];
export type AudioCodecAction = (typeof AUDIO_CODEC_ACTIONS)[number];

export type AudioProjectorListRequest = {
  type: "audio_projector_list";
  request_id?: RpcRequestId;
};

export type AudioProjectorProjectRequest = {
  type: "audio_projector_project";
  request_id?: RpcRequestId;
  audio_pcm?: Float32Array | readonly number[];
  audio_sample_rate?: number;
  audio_features?: readonly (readonly number[])[];
  text_embeds?: readonly (readonly number[])[];
  insert_index?: number;
};

export type AudioCodecRpcRequest = {
  type: "audio_codec";
  request_id?: RpcRequestId;
  action: AudioCodecAction;
  codec?: string;
  tokens?: readonly number[] | readonly (readonly number[])[];
  scale_ratios?: readonly number[];
  return_wav?: boolean;
};

export type AudioProjectorRpcRequest =
  | AudioProjectorListRequest
  | AudioProjectorProjectRequest
  | AudioCodecRpcRequest;

export type AudioProjectorRpcProgress = {
  type: "audio_projector_progress";
  stage: "preprocessing" | "projecting" | "codec" | "complete";
  message: string;
  request_id?: RpcRequestId;
};

export type AudioProjectorListResponse = {
  type: "audio_projectors";
  projectors: string[];
  request_id?: RpcRequestId;
};

export type AudioProjectorProjectedResponse = {
  type: "audio_projected";
  embeddings: unknown;
  frame_count: number;
  request_id?: RpcRequestId;
};

export type AudioCodecRpcResponse = {
  type: "audio_codec_result";
  action: AudioCodecAction;
  payload: Record<string, unknown>;
  request_id?: RpcRequestId;
};

export type AudioProjectorRpcError = {
  type: "error";
  command: AudioProjectorRpcCommand;
  message: string;
  request_id?: RpcRequestId;
};

export type AudioProjectorRpcResponse =
  | AudioProjectorListResponse
  | AudioProjectorProjectedResponse
  | AudioCodecRpcResponse
  | AudioProjectorRpcError;

export type AudioProjectorExecutionOptions = RpcExecutionOptions<AudioProjectorRpcProgress> & {
  controller?: unknown;
};

export function buildAudioProjectorListRequest(request_id?: RpcRequestId): AudioProjectorListRequest {
  return request_id !== undefined ? { type: "audio_projector_list", request_id } : { type: "audio_projector_list" };
}

export function buildAudioProjectorProjectRequest(
  options: Omit<AudioProjectorProjectRequest, "type">,
): AudioProjectorProjectRequest {
  const hasPcm =
    options.audio_pcm !== undefined &&
    (options.audio_pcm instanceof Float32Array ? options.audio_pcm.length > 0 : options.audio_pcm.length > 0);
  const hasFeatures = Array.isArray(options.audio_features) && options.audio_features.length > 0;
  if (!hasPcm && !hasFeatures) {
    throw new Error("buildAudioProjectorProjectRequest requires non-empty audio_pcm or audio_features.");
  }
  if (hasPcm) {
    if (options.audio_sample_rate === undefined) {
      throw new Error("buildAudioProjectorProjectRequest requires audio_sample_rate when audio_pcm is provided.");
    }
    rpcAssertPositiveInt(options.audio_sample_rate, "audio_sample_rate");
  }
  if (options.insert_index !== undefined && (!Number.isInteger(options.insert_index) || options.insert_index < 0)) {
    throw new Error(`Invalid insert_index: ${String(options.insert_index)}`);
  }
  return { type: "audio_projector_project", ...options };
}

export function buildAudioCodecRpcRequest(options: Omit<AudioCodecRpcRequest, "type">): AudioCodecRpcRequest {
  if (!AUDIO_CODEC_ACTIONS.includes(options.action)) {
    throw new Error(`Unsupported audio_codec action: ${String(options.action)}`);
  }
  if (options.action === "spec" && (typeof options.codec !== "string" || !options.codec.trim())) {
    throw new Error("audio_codec action 'spec' requires a non-empty codec name.");
  }
  if ((options.action === "align" || options.action === "decode") && (!Array.isArray(options.tokens) || options.tokens.length === 0)) {
    throw new Error(`audio_codec action '${options.action}' requires non-empty tokens.`);
  }
  return { type: "audio_codec", ...options };
}

export function isAudioProjectorRpcResponse(value: unknown): value is AudioProjectorRpcResponse {
  if (!rpcIsObject(value)) return false;
  const kind = Reflect.get(value, "type");
  if (kind === "audio_projectors") return Array.isArray(Reflect.get(value, "projectors"));
  if (kind === "audio_projected") return typeof Reflect.get(value, "frame_count") === "number";
  if (kind === "audio_codec_result") {
    const action = Reflect.get(value, "action");
    return (
      typeof action === "string" &&
      AUDIO_CODEC_ACTIONS.some((entry) => entry === action) &&
      rpcIsObject(Reflect.get(value, "payload"))
    );
  }
  if (kind === "error") {
    const cmd = Reflect.get(value, "command");
    return (
      typeof cmd === "string" &&
      AUDIO_PROJECTOR_RPC_COMMANDS.some((entry) => entry === cmd) &&
      typeof Reflect.get(value, "message") === "string"
    );
  }
  return false;
}

function apResolveRuntime(provided?: RpcPyodideLike): RpcPyodideLike {
  const runtime = provided ?? resolveDefaultRpcRuntime();
  if (!runtime) {
    throw new Error("Pyodide runtime is not ready for audio projector RPC.");
  }
  return runtime;
}

/** Execute a typed audio projector / audio codec RPC command against Python `engine/audio_projectors.py` & `engine/worker_rpc.py`. */
export async function executeAudioProjectorRpc(
  request: AudioProjectorRpcRequest,
  options: AudioProjectorExecutionOptions = {},
): Promise<AudioProjectorRpcResponse> {
  const reqId = request.request_id;
  try {
    rpcCheckAborted(options.signal, `Audio projector RPC (${request.type})`);

    if (request.type === "audio_projector_list") {
      const runtime = apResolveRuntime(options.pyodide);
      const apMod = runtime.pyimport("engine.audio_projectors");
      try {
        const listProxy = rpcCallMethod(apMod, "list_audio_projectors", []);
        try {
          const projectors = rpcReadStringArray(listProxy);
          return reqId !== undefined
            ? { type: "audio_projectors", projectors, request_id: reqId }
            : { type: "audio_projectors", projectors };
        } finally {
          rpcDestroyProxy(listProxy);
        }
      } finally {
        rpcDestroyProxy(apMod);
      }
    }

    let ownedModule: unknown = null;
    let ownedController: unknown = null;
    try {
      let controller = options.controller;
      const runtime = controller ? options.pyodide : apResolveRuntime(options.pyodide);
      if (!controller) {
        if (!runtime) throw new Error("Pyodide runtime is not ready for audio projector RPC.");
        ownedModule = runtime.pyimport("engine.worker_rpc");
        ownedController = rpcCallMethod(ownedModule, "WorkerRpcController", []);
        controller = ownedController;
      }

      if (request.type === "audio_projector_project") {
        const validated = buildAudioProjectorProjectRequest({
          audio_pcm: request.audio_pcm,
          audio_sample_rate: request.audio_sample_rate,
          audio_features: request.audio_features,
          text_embeds: request.text_embeds,
          insert_index: request.insert_index,
          request_id: reqId,
        });
        options.onProgress?.({
          type: "audio_projector_progress",
          stage: "projecting",
          message: validated.audio_pcm
            ? `Projecting PCM audio (${validated.audio_sample_rate} Hz)`
            : "Projecting mel audio features",
          ...(reqId !== undefined && { request_id: reqId }),
        });

        const audioInput = validated.audio_pcm ?? validated.audio_features;
        const projectedProxy = rpcCallKwargs(controller, "project_audio_for_generate", [audioInput], {
          ...(validated.text_embeds !== undefined && { text_embeds: validated.text_embeds }),
          ...(validated.insert_index !== undefined && { insert_index: validated.insert_index }),
          ...(validated.audio_sample_rate !== undefined && { src_sample_rate: validated.audio_sample_rate }),
        });
        try {
          const embeddings = rpcToJsValue(projectedProxy);
          const frameCount = Array.isArray(embeddings) ? embeddings.length : 0;
          options.onProgress?.({
            type: "audio_projector_progress",
            stage: "complete",
            message: `Projected ${frameCount} audio frames`,
            ...(reqId !== undefined && { request_id: reqId }),
          });
          return reqId !== undefined
            ? { type: "audio_projected", embeddings, frame_count: frameCount, request_id: reqId }
            : { type: "audio_projected", embeddings, frame_count: frameCount };
        } finally {
          rpcDestroyProxy(projectedProxy);
        }
      }

      const validated = buildAudioCodecRpcRequest({
        action: request.action,
        codec: request.codec,
        tokens: request.tokens,
        scale_ratios: request.scale_ratios,
        return_wav: request.return_wav,
        request_id: reqId,
      });
      options.onProgress?.({
        type: "audio_projector_progress",
        stage: "codec",
        message: `Dispatching audio_codec action=${validated.action}`,
        ...(reqId !== undefined && { request_id: reqId }),
      });

      let pyPayload: unknown = null;
      let rawResp: unknown = null;
      try {
        const arg = runtime?.toPy ? (pyPayload = runtime.toPy(validated)) : validated;
        rawResp = rpcCallMethod(controller, "dispatch", [arg]);
        const plain = rpcToPlainObject(rawResp);
        if (!plain) {
          throw new Error("Invalid audio_codec RPC response from Python worker_rpc.");
        }
        if (Reflect.get(plain, "type") === "error") {
          const msg = Reflect.get(plain, "message");
          const message = typeof msg === "string" && msg.length > 0 ? msg : "audio_codec RPC failed.";
          return reqId !== undefined
            ? { type: "error", command: "audio_codec", message, request_id: reqId }
            : { type: "error", command: "audio_codec", message };
        }
        options.onProgress?.({
          type: "audio_projector_progress",
          stage: "complete",
          message: `Completed audio_codec action=${validated.action}`,
          ...(reqId !== undefined && { request_id: reqId }),
        });
        return reqId !== undefined
          ? { type: "audio_codec_result", action: validated.action, payload: plain, request_id: reqId }
          : { type: "audio_codec_result", action: validated.action, payload: plain };
      } finally {
        rpcDestroyProxy(rawResp);
        rpcDestroyProxy(pyPayload);
      }
    } finally {
      rpcDestroyProxy(ownedController);
      rpcDestroyProxy(ownedModule);
    }
  } catch (error) {
    return reqId !== undefined
      ? { type: "error", command: request.type, message: rpcErrorText(error), request_id: reqId }
      : { type: "error", command: request.type, message: rpcErrorText(error) };
  }
}
