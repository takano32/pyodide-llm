// worker/asr.ts (T3141.1.2): Typed RPC protocol, state management, and Pyodide execution handlers
// wiring offline ASR (`src/python/engine/asr.py`, Whisper / Moonshine) into `src/runtime/worker/`.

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
  rpcReadNumber,
  rpcReadNumberArray,
  rpcReadString,
  rpcToJsValue,
  rpcToPlainObject,
  type RpcExecutionOptions,
  type RpcPyodideLike,
  type RpcRequestId,
} from "./rpc-helpers.ts";

export const ASR_RPC_COMMANDS = ["asr_transcribe", "asr_format_subtitles", "asr_status"] as const;
export const ASR_ARCHITECTURES = ["whisper", "moonshine"] as const;
export const ASR_SUBTITLE_FORMATS = ["srt", "vtt"] as const;
export const ASR_TASKS = ["transcribe", "translate"] as const;

export type AsrRpcCommand = (typeof ASR_RPC_COMMANDS)[number];
export type AsrArchitecture = (typeof ASR_ARCHITECTURES)[number];
export type AsrSubtitleFormat = (typeof ASR_SUBTITLE_FORMATS)[number];
export type AsrTask = (typeof ASR_TASKS)[number];

export type AsrSegmentRpc = {
  start_sec: number;
  end_sec: number;
  text: string;
  tokens?: number[];
};

export type AsrTranscribeRequest = {
  type: "asr_transcribe";
  request_id?: RpcRequestId;
  pcm: Float32Array | readonly number[];
  sample_rate: number;
  architecture?: AsrArchitecture;
  language?: string;
  task?: AsrTask;
  subtitle_format?: AsrSubtitleFormat;
  strip_fillers?: boolean;
  restore_punctuation?: boolean;
  max_tokens?: number;
};

export type AsrFormatSubtitlesRequest = {
  type: "asr_format_subtitles";
  request_id?: RpcRequestId;
  segments: readonly AsrSegmentRpc[];
  format: AsrSubtitleFormat;
};

export type AsrStatusRequest = {
  type: "asr_status";
  request_id?: RpcRequestId;
};

export type AsrRpcRequest = AsrTranscribeRequest | AsrFormatSubtitlesRequest | AsrStatusRequest;

export type AsrRpcProgress = {
  type: "asr_progress";
  stage: "vad" | "transcribing" | "postprocessing" | "complete";
  message: string;
  request_id?: RpcRequestId;
};

export type AsrTranscribedResponse = {
  type: "asr_transcript";
  architecture: AsrArchitecture;
  text: string;
  language: string;
  segments: AsrSegmentRpc[];
  silent: boolean;
  subtitles?: string;
  subtitle_format?: AsrSubtitleFormat;
  request_id?: RpcRequestId;
};

export type AsrFormattedSubtitlesResponse = {
  type: "asr_subtitles";
  format: AsrSubtitleFormat;
  content: string;
  segment_count: number;
  request_id?: RpcRequestId;
};

export type AsrStatusResponse = {
  type: "asr_status";
  ready: boolean;
  architecture: AsrArchitecture | null;
  last_language: string | null;
  request_id?: RpcRequestId;
};

export type AsrRpcError = {
  type: "error";
  command: AsrRpcCommand;
  message: string;
  request_id?: RpcRequestId;
};

export type AsrRpcResponse =
  | AsrTranscribedResponse
  | AsrFormattedSubtitlesResponse
  | AsrStatusResponse
  | AsrRpcError;

export type AsrExecutionOptions = RpcExecutionOptions<AsrRpcProgress> & {
  asrModel?: unknown;
};

let activeAsrArchitecture: AsrArchitecture | null = null;
let lastAsrLanguage: string | null = null;

export const activeAsrStateNow = () => ({
  architecture: activeAsrArchitecture,
  lastLanguage: lastAsrLanguage,
});

export function clearActiveAsrState(): void {
  activeAsrArchitecture = null;
  lastAsrLanguage = null;
}

export function buildAsrTranscribeRequest(options: Omit<AsrTranscribeRequest, "type">): AsrTranscribeRequest {
  const pcmLen = options.pcm instanceof Float32Array ? options.pcm.length : Array.isArray(options.pcm) ? options.pcm.length : 0;
  if (pcmLen === 0) {
    throw new Error("buildAsrTranscribeRequest requires non-empty pcm samples.");
  }
  rpcAssertPositiveInt(options.sample_rate, "sample_rate");
  if (options.architecture !== undefined && !ASR_ARCHITECTURES.includes(options.architecture)) {
    throw new Error(`Unsupported ASR architecture: ${String(options.architecture)}`);
  }
  if (options.task !== undefined && !ASR_TASKS.includes(options.task)) {
    throw new Error(`Unsupported ASR task: ${String(options.task)}`);
  }
  if (options.subtitle_format !== undefined && !ASR_SUBTITLE_FORMATS.includes(options.subtitle_format)) {
    throw new Error(`Unsupported ASR subtitle_format: ${String(options.subtitle_format)}`);
  }
  if (options.max_tokens !== undefined) {
    rpcAssertPositiveInt(options.max_tokens, "max_tokens");
  }
  return { type: "asr_transcribe", ...options };
}

export function buildAsrFormatSubtitlesRequest(
  options: Omit<AsrFormatSubtitlesRequest, "type">,
): AsrFormatSubtitlesRequest {
  if (!Array.isArray(options.segments)) {
    throw new Error("buildAsrFormatSubtitlesRequest requires a segments array.");
  }
  if (!ASR_SUBTITLE_FORMATS.includes(options.format)) {
    throw new Error(`Unsupported ASR subtitle format: ${String(options.format)}`);
  }
  return { type: "asr_format_subtitles", ...options };
}

export function buildAsrStatusRequest(request_id?: RpcRequestId): AsrStatusRequest {
  return request_id !== undefined ? { type: "asr_status", request_id } : { type: "asr_status" };
}

export function isAsrRpcResponse(value: unknown): value is AsrRpcResponse {
  if (!rpcIsObject(value)) return false;
  const kind = Reflect.get(value, "type");
  if (kind === "asr_transcript") {
    return (
      typeof Reflect.get(value, "text") === "string" &&
      Array.isArray(Reflect.get(value, "segments")) &&
      typeof Reflect.get(value, "silent") === "boolean"
    );
  }
  if (kind === "asr_subtitles") {
    return (
      typeof Reflect.get(value, "content") === "string" &&
      typeof Reflect.get(value, "segment_count") === "number"
    );
  }
  if (kind === "asr_status") return typeof Reflect.get(value, "ready") === "boolean";
  if (kind === "error") {
    const cmd = Reflect.get(value, "command");
    return (
      typeof cmd === "string" &&
      ASR_RPC_COMMANDS.some((entry) => entry === cmd) &&
      typeof Reflect.get(value, "message") === "string"
    );
  }
  return false;
}

function asrResolveRuntime(provided?: RpcPyodideLike): RpcPyodideLike {
  const runtime = provided ?? resolveDefaultRpcRuntime();
  if (!runtime) {
    throw new Error("Pyodide runtime is not ready for offline ASR RPC.");
  }
  return runtime;
}

function asrExtractSegments(rawSegments: unknown): AsrSegmentRpc[] {
  const jsVal = rpcToJsValue(rawSegments);
  if (!Array.isArray(jsVal)) return [];
  const out: AsrSegmentRpc[] = [];
  for (const item of jsVal) {
    const plain = rpcToPlainObject(item);
    const startSec = plain
      ? rpcReadNumber(plain, "start_sec", rpcReadNumber(plain, "start", 0))
      : Number(rpcGetAttr(item, "start_sec") ?? rpcGetAttr(item, "start") ?? 0);
    const endSec = plain
      ? rpcReadNumber(plain, "end_sec", rpcReadNumber(plain, "end", startSec))
      : Number(rpcGetAttr(item, "end_sec") ?? rpcGetAttr(item, "end") ?? startSec);
    const text = plain ? rpcReadString(plain, "text", "") : String(rpcGetAttr(item, "text") ?? "");
    const rawTokens = plain ? Reflect.get(plain, "tokens") : rpcGetAttr(item, "tokens");
    const tokens = rawTokens !== undefined && rawTokens !== null ? rpcReadNumberArray(rawTokens) : undefined;
    out.push(tokens && tokens.length > 0 ? { start_sec: startSec, end_sec: endSec, text, tokens } : { start_sec: startSec, end_sec: endSec, text });
  }
  return out;
}

/** Execute a typed offline ASR (Whisper / Moonshine) RPC command against Python `engine/asr.py`. */
export async function executeAsrRpc(
  request: AsrRpcRequest,
  options: AsrExecutionOptions = {},
): Promise<AsrRpcResponse> {
  const reqId = request.request_id;
  try {
    rpcCheckAborted(options.signal, `ASR RPC (${request.type})`);

    if (request.type === "asr_status") {
      const ready = options.asrModel !== undefined && options.asrModel !== null;
      return reqId !== undefined
        ? {
            type: "asr_status",
            ready,
            architecture: activeAsrArchitecture,
            last_language: lastAsrLanguage,
            request_id: reqId,
          }
        : {
            type: "asr_status",
            ready,
            architecture: activeAsrArchitecture,
            last_language: lastAsrLanguage,
          };
    }

    const runtime = asrResolveRuntime(options.pyodide);
    const asrMod = runtime.pyimport("engine.asr");
    try {
      if (request.type === "asr_format_subtitles") {
        const validated = buildAsrFormatSubtitlesRequest({
          segments: request.segments,
          format: request.format,
          request_id: reqId,
        });
        const fnName = validated.format === "srt" ? "format_srt" : "format_vtt";
        const formatted = rpcCallMethod(asrMod, fnName, [validated.segments]);
        const content = typeof formatted === "string" ? formatted : String(rpcToJsValue(formatted) ?? "");
        return reqId !== undefined
          ? {
              type: "asr_subtitles",
              format: validated.format,
              content,
              segment_count: validated.segments.length,
              request_id: reqId,
            }
          : {
              type: "asr_subtitles",
              format: validated.format,
              content,
              segment_count: validated.segments.length,
            };
      }

      const validated = buildAsrTranscribeRequest({
        pcm: request.pcm,
        sample_rate: request.sample_rate,
        architecture: request.architecture,
        language: request.language,
        task: request.task,
        subtitle_format: request.subtitle_format,
        strip_fillers: request.strip_fillers,
        restore_punctuation: request.restore_punctuation,
        max_tokens: request.max_tokens,
        request_id: reqId,
      });

      const architecture: AsrArchitecture = validated.architecture ?? "whisper";
      const language = validated.language ?? "auto";

      options.onProgress?.({
        type: "asr_progress",
        stage: "vad",
        message: `Checking voice activity (${architecture}, ${validated.sample_rate} Hz)`,
        ...(reqId !== undefined && { request_id: reqId }),
      });

      const silentResult = rpcCallMethod(asrMod, "is_silent_or_noise", [validated.pcm]);
      const silent = Boolean(rpcToJsValue(silentResult));
      if (silent) {
        activeAsrArchitecture = architecture;
        lastAsrLanguage = language;
        options.onProgress?.({
          type: "asr_progress",
          stage: "complete",
          message: "Audio clip detected as silence/noise",
          ...(reqId !== undefined && { request_id: reqId }),
        });
        return reqId !== undefined
          ? {
              type: "asr_transcript",
              architecture,
              text: "",
              language,
              segments: [],
              silent: true,
              request_id: reqId,
            }
          : {
              type: "asr_transcript",
              architecture,
              text: "",
              language,
              segments: [],
              silent: true,
            };
      }

      const asrModel = options.asrModel;
      if (!asrModel) {
        throw new Error(`Offline ASR (${architecture}) requires a loaded AsrModel instance.`);
      }

      rpcCheckAborted(options.signal, "ASR transcription");
      options.onProgress?.({
        type: "asr_progress",
        stage: "transcribing",
        message: `Transcribing audio with offline ${architecture} model`,
        ...(reqId !== undefined && { request_id: reqId }),
      });

      const transcriptProxy = rpcCallKwargs(asrModel, "transcribe", [validated.pcm], {
        sample_rate: validated.sample_rate,
        ...(validated.language !== undefined && { language: validated.language }),
        ...(validated.task !== undefined && { task: validated.task }),
        ...(validated.max_tokens !== undefined && { max_tokens: validated.max_tokens }),
      });

      try {
        const plain = rpcToPlainObject(transcriptProxy);
        let text = plain ? rpcReadString(plain, "text", "") : String(rpcGetAttr(transcriptProxy, "text") ?? "");
        const resolvedLang = plain
          ? rpcReadString(plain, "language", language)
          : String(rpcGetAttr(transcriptProxy, "language") ?? language);
        const rawSegments = plain ? Reflect.get(plain, "segments") : rpcGetAttr(transcriptProxy, "segments");
        let segments = asrExtractSegments(rawSegments);

        if (validated.strip_fillers || validated.restore_punctuation) {
          options.onProgress?.({
            type: "asr_progress",
            stage: "postprocessing",
            message: "Post-processing ASR transcript",
            ...(reqId !== undefined && { request_id: reqId }),
          });
          const postText = rpcCallKwargs(asrMod, "postprocess_asr_text", [text], {
            strip_fillers: validated.strip_fillers === true,
            restore_punctuation: validated.restore_punctuation === true,
          });
          text = typeof postText === "string" ? postText : String(rpcToJsValue(postText) ?? text);
          const postSegsProxy = rpcCallKwargs(asrMod, "postprocess_asr_segments", [segments], {
            strip_fillers: validated.strip_fillers === true,
            restore_punctuation: validated.restore_punctuation === true,
          });
          try {
            segments = asrExtractSegments(postSegsProxy);
          } finally {
            rpcDestroyProxy(postSegsProxy);
          }
        }

        let subtitles: string | undefined;
        if (validated.subtitle_format) {
          const fnName = validated.subtitle_format === "srt" ? "format_srt" : "format_vtt";
          const formatted = rpcCallMethod(asrMod, fnName, [segments]);
          subtitles = typeof formatted === "string" ? formatted : String(rpcToJsValue(formatted) ?? "");
        }

        activeAsrArchitecture = architecture;
        lastAsrLanguage = resolvedLang;

        options.onProgress?.({
          type: "asr_progress",
          stage: "complete",
          message: `Transcribed ${segments.length} segment(s)`,
          ...(reqId !== undefined && { request_id: reqId }),
        });

        return {
          type: "asr_transcript",
          architecture,
          text,
          language: resolvedLang,
          segments,
          silent: false,
          ...(subtitles !== undefined && { subtitles, subtitle_format: validated.subtitle_format }),
          ...(reqId !== undefined && { request_id: reqId }),
        };
      } finally {
        rpcDestroyProxy(transcriptProxy);
      }
    } finally {
      rpcDestroyProxy(asrMod);
    }
  } catch (error) {
    return reqId !== undefined
      ? { type: "error", command: request.type, message: rpcErrorText(error), request_id: reqId }
      : { type: "error", command: request.type, message: rpcErrorText(error) };
  }
}
