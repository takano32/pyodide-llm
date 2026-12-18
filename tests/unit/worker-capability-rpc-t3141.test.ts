// tests/unit/worker-capability-rpc-t3141.test.ts (T3141.1.1, T3141.1.2):
// Unit & contract tests verifying message typing, payload builders, dispatch, progress/error handling,
// AbortSignal cancellation, PyProxy cleanup, and Python RPC wiring for all 6 worker capabilities:
//   1. LoRA adapter (convert/lora.py)
//   2. Speculative decoding (engine/speculative.py)
//   3. Encoder embed / rerank (engine/worker_rpc.py)
//   4. Seq2Seq encoder-decoder (engine/seq2seq.py & engine/worker_rpc.py)
//   5. Audio projectors & codecs (engine/audio_projectors.py & engine/worker_rpc.py)
//   6. Offline ASR Whisper / Moonshine (engine/asr.py)

import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { beforeEach, describe, expect, it } from "vitest";

import {
  ASR_RPC_COMMANDS,
  activeAsrStateNow,
  buildAsrFormatSubtitlesRequest,
  buildAsrStatusRequest,
  buildAsrTranscribeRequest,
  clearActiveAsrState,
  executeAsrRpc,
  isAsrRpcResponse,
} from "../../src/runtime/worker/asr.ts";
import {
  AUDIO_PROJECTOR_RPC_COMMANDS,
  buildAudioCodecRpcRequest,
  buildAudioProjectorListRequest,
  buildAudioProjectorProjectRequest,
  executeAudioProjectorRpc,
  isAudioProjectorRpcResponse,
} from "../../src/runtime/worker/audio-projectors.ts";
import {
  CAPABILITY_RPC_COMMANDS,
  dispatchCapabilityRpc,
  isCapabilityRpcCommand,
  isCapabilityRpcRequest,
  type CapabilityRpcProgress,
} from "../../src/runtime/worker/capability-rpc.ts";
import {
  ENCODER_RERANKER_RPC_COMMANDS,
  buildEmbedRpcRequest,
  buildRerankRpcRequest,
  executeEncoderRerankerRpc,
  isEmbedRpcResponse,
  isRerankRpcResponse,
} from "../../src/runtime/worker/encoder-reranker.ts";
import {
  LORA_RPC_COMMANDS,
  activeLoraAdapterNow,
  buildLoraApplyRequest,
  buildLoraClearRequest,
  buildLoraParseConfigRequest,
  buildLoraStatusRequest,
  clearActiveLoraAdapter,
  executeLoraRpc,
  isLoraRpcResponse,
} from "../../src/runtime/worker/lora.ts";
import type { RpcPyProxy, RpcPyodideLike } from "../../src/runtime/worker/rpc-helpers.ts";
import {
  SEQ2SEQ_RPC_COMMANDS,
  buildSeq2SeqEncodeRequest,
  buildSeq2SeqGenerateRequest,
  buildSeq2SeqResetRequest,
  executeSeq2SeqRpc,
  isSeq2SeqRpcResponse,
} from "../../src/runtime/worker/seq2seq.ts";
import {
  SPECULATIVE_RPC_COMMANDS,
  buildSpeculativeConfigureRequest,
  buildSpeculativeEstimateRequest,
  buildSpeculativeGenerateRequest,
  clearSpeculativeState,
  executeSpeculativeRpc,
  isSpeculativeRpcResponse,
  speculativeConfigNow,
  speculativeStatsNow,
} from "../../src/runtime/worker/speculative.ts";

const REPO_ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../..");

function makeTrackedProxy<T extends object>(obj: T): { proxy: T & RpcPyProxy; isDestroyed: () => boolean } {
  let destroyed = false;
  const proxy = Object.assign(obj, {
    destroy() {
      destroyed = true;
    },
  });
  return { proxy, isDestroyed: () => destroyed };
}

describe("T3141.1 worker capability RPC protocol & dispatch", () => {
  beforeEach(() => {
    clearActiveLoraAdapter();
    clearSpeculativeState();
    clearActiveAsrState();
  });

  it("registers all 6 capability command families in CAPABILITY_RPC_COMMANDS", () => {
    const expected = [
      ...LORA_RPC_COMMANDS,
      ...SPECULATIVE_RPC_COMMANDS,
      ...ENCODER_RERANKER_RPC_COMMANDS,
      ...SEQ2SEQ_RPC_COMMANDS,
      ...AUDIO_PROJECTOR_RPC_COMMANDS,
      ...ASR_RPC_COMMANDS,
    ];
    expect(CAPABILITY_RPC_COMMANDS).toEqual(expected);
    for (const cmd of expected) {
      expect(isCapabilityRpcCommand(cmd)).toBe(true);
      expect(isCapabilityRpcRequest({ type: cmd })).toBe(true);
    }
    expect(isCapabilityRpcCommand("nonexistent_rpc")).toBe(false);
    expect(isCapabilityRpcRequest({ type: "nonexistent_rpc" })).toBe(false);
    expect(isCapabilityRpcRequest(null)).toBe(false);
  });

  describe("T3141.1.1: LoRA adapter RPC (convert/lora.py)", () => {
    it("validates payload builders and rejects malformed inputs", () => {
      expect(() => buildLoraParseConfigRequest({ config: "   " })).toThrow(/non-empty JSON/);
      expect(() =>
        buildLoraApplyRequest({
          source_label: "",
          format: "safetensors",
          adapter_bytes: new Uint8Array([1]),
          base_weights: {},
          config: "{}",
        }),
      ).toThrow(/source_label/);
      expect(() =>
        buildLoraApplyRequest({
          source_label: "ja-coder",
          format: "safetensors",
          adapter_bytes: new Uint8Array(0),
          base_weights: {},
          config: "{}",
        }),
      ).toThrow(/adapter_bytes/);
      expect(() =>
        buildLoraApplyRequest({
          source_label: "ja-coder",
          format: "safetensors",
          adapter_bytes: new Uint8Array([1, 2]),
          base_weights: {},
        }),
      ).toThrow(/requires config/);
      expect(() =>
        buildLoraApplyRequest({
          source_label: "gguf-lora",
          format: "gguf",
          adapter_bytes: new Uint8Array([1, 2]),
          base_weights: {},
          scale: -1,
        }),
      ).toThrow(/scale/);
    });

    it("parses config, applies safetensors/GGUF adapters with progress, quantizes, and clears state", async () => {
      const destroyedFlags: Array<() => boolean> = [];
      let quantizedCalls = 0;

      const pyodideMock: RpcPyodideLike = {
        pyimport(name: string) {
          expect(name).toBe("convert.lora");
          const mod = makeTrackedProxy({
            parse_adapter_config(raw: string) {
              const parsed = JSON.parse(raw) as Record<string, unknown>;
              const cfg = makeTrackedProxy({
                toJs: () => parsed,
              });
              destroyedFlags.push(cfg.isDestroyed);
              return cfg.proxy;
            },
            lora_scaling(r: number, alpha: number, opts?: { use_rslora?: boolean }) {
              return opts?.use_rslora ? alpha / Math.sqrt(r) : alpha / r;
            },
            merge_lora_weights(baseWeights: Record<string, unknown>) {
              const merged = makeTrackedProxy({
                toJs: () => ({ ...baseWeights }),
              });
              destroyedFlags.push(merged.isDestroyed);
              return merged.proxy;
            },
            merge_gguf_lora_weights(baseWeights: Record<string, unknown>) {
              const merged = makeTrackedProxy({
                toJs: () => ({ ...baseWeights }),
              });
              destroyedFlags.push(merged.isDestroyed);
              return merged.proxy;
            },
            quantize_merged_weight() {
              quantizedCalls += 1;
              const q = makeTrackedProxy({ toJs: () => [new Int8Array(4), new Float32Array(1)] });
              destroyedFlags.push(q.isDestroyed);
              return q.proxy;
            },
          });
          destroyedFlags.push(mod.isDestroyed);
          return mod.proxy;
        },
      };

      const parseResp = await dispatchCapabilityRpc(
        buildLoraParseConfigRequest({
          request_id: "lora-1",
          config: { r: 8, lora_alpha: 16, target_modules: ["q_proj", "v_proj"], use_rslora: false },
        }),
        { pyodide: pyodideMock },
      );
      expect(isLoraRpcResponse(parseResp)).toBe(true);
      expect(parseResp.type).toBe("lora_config");
      if (parseResp.type === "lora_config") {
        expect(parseResp.config.scaling).toBe(2);
        expect(parseResp.config.target_modules).toEqual(["q_proj", "v_proj"]);
      }

      const progress: CapabilityRpcProgress[] = [];
      const applyResp = await dispatchCapabilityRpc(
        buildLoraApplyRequest({
          request_id: "lora-2",
          source_label: "ja-coder.safetensors",
          format: "safetensors",
          adapter_bytes: new Uint8Array([1, 2, 3, 4]),
          base_weights: { "layers.0.q_proj.weight": [1, 2], "layers.0.v_proj.weight": [3, 4] },
          config: { r: 8, lora_alpha: 16, target_modules: ["q_proj", "v_proj"] },
          quant_dtype: "int8",
        }),
        { pyodide: pyodideMock, onProgress: (ev) => progress.push(ev) },
      );

      expect(applyResp.type).toBe("lora_applied");
      if (applyResp.type === "lora_applied") {
        expect(applyResp.merged_count).toBe(2);
        expect(applyResp.quantized_count).toBe(2);
        expect(applyResp.adapter.sourceLabel).toBe("ja-coder.safetensors");
        expect(applyResp.adapter.quantDtype).toBe("int8");
      }
      expect(quantizedCalls).toBe(2);
      expect(progress.map((p) => p.stage)).toEqual(["parsing", "merging", "quantizing", "ready"]);
      expect(activeLoraAdapterNow()?.sourceLabel).toBe("ja-coder.safetensors");

      const statusResp = await executeLoraRpc(buildLoraStatusRequest("lora-3"));
      expect(statusResp.type).toBe("lora_status");
      if (statusResp.type === "lora_status") {
        expect(statusResp.active).toBe(true);
      }

      const clearResp = await executeLoraRpc(buildLoraClearRequest("lora-4"));
      expect(clearResp.type).toBe("lora_cleared");
      if (clearResp.type === "lora_cleared") {
        expect(clearResp.cleared).toBe(true);
      }
      expect(activeLoraAdapterNow()).toBeNull();

      // Verify GGUF path without config
      const ggufResp = await executeLoraRpc(
        buildLoraApplyRequest({
          source_label: "adapter.gguf",
          format: "gguf",
          adapter_bytes: new Uint8Array([0x47, 0x47, 0x55, 0x46]),
          base_weights: { "blk.0.attn_q.weight": [1, 2] },
          scale: 0.75,
        }),
        { pyodide: pyodideMock },
      );
      expect(ggufResp.type).toBe("lora_applied");
      expect(destroyedFlags.length).toBeGreaterThan(0);
      expect(destroyedFlags.every((fn) => fn())).toBe(true);
    });

    it("returns structured error on AbortSignal cancellation", async () => {
      const controller = new AbortController();
      controller.abort("user cancelled");
      const resp = await executeLoraRpc(buildLoraStatusRequest("abort-1"), { signal: controller.signal });
      expect(resp.type).toBe("error");
      if (resp.type === "error") {
        expect(resp.message).toContain("aborted");
        expect(resp.request_id).toBe("abort-1");
      }
    });
  });

  describe("T3141.1.1: Speculative decoding RPC (engine/speculative.py)", () => {
    it("configures, estimates speedup, generates tokens with stats, and cleans up proxies", async () => {
      const destroyedFlags: Array<() => boolean> = [];
      const pyodideMock: RpcPyodideLike = {
        pyimport(name: string) {
          expect(name).toBe("engine.speculative");
          const mod = makeTrackedProxy({
            expected_tokens_per_round(alpha: number, opts?: { k?: number }) {
              const k = opts?.k ?? 4;
              return (1 - alpha ** (k + 1)) / (1 - alpha);
            },
            estimate_batch_speculative_speedup(alpha: number, opts?: { k?: number }) {
              const k = opts?.k ?? 4;
              const expected = (1 - alpha ** (k + 1)) / (1 - alpha);
              return expected / (k / 5.0 + 1.15);
            },
            SpeculativeDecoder(_draft: unknown, _target: unknown, _k: number) {
              const decoder = makeTrackedProxy({
                generate() {
                  const toks = makeTrackedProxy({ toJs: () => [42, 43, 44, 45] });
                  destroyedFlags.push(toks.isDestroyed);
                  return toks.proxy;
                },
                stats: {
                  rounds: 2,
                  drafted: 4,
                  accepted: 3,
                  emitted: 4,
                  acceptance_rate: 0.75,
                  verify_batch_calls: 2,
                  verify_sequential_calls: 0,
                },
              });
              destroyedFlags.push(decoder.isDestroyed);
              return decoder.proxy;
            },
          });
          destroyedFlags.push(mod.isDestroyed);
          return mod.proxy;
        },
      };

      const cfgResp = await dispatchCapabilityRpc(
        buildSpeculativeConfigureRequest({
          request_id: "spec-1",
          draft_model_id: "qwen2.5-0.5b",
          target_model_id: "qwen2.5-3b",
          k: 4,
          temperature: 0.0,
        }),
      );
      expect(isSpeculativeRpcResponse(cfgResp)).toBe(true);
      expect(cfgResp.type).toBe("speculative_configured");
      expect(speculativeConfigNow()?.k).toBe(4);

      const estResp = await dispatchCapabilityRpc(
        buildSpeculativeEstimateRequest({ request_id: "spec-2", alpha: 0.8, k: 4 }),
        { pyodide: pyodideMock },
      );
      expect(estResp.type).toBe("speculative_estimate");
      if (estResp.type === "speculative_estimate") {
        expect(estResp.expected_tokens_per_round).toBeGreaterThan(3.0);
        expect(estResp.estimated_speedup).toBeGreaterThan(1.5);
      }

      const progress: CapabilityRpcProgress[] = [];
      const genResp = await dispatchCapabilityRpc(
        buildSpeculativeGenerateRequest({
          request_id: "spec-3",
          prompt_tokens: [1, 2, 3],
          max_new_tokens: 4,
        }),
        {
          pyodide: pyodideMock,
          draftModel: { id: "draft" },
          targetModel: { id: "target" },
          onProgress: (ev) => progress.push(ev),
        },
      );
      expect(genResp.type).toBe("speculative_generated");
      if (genResp.type === "speculative_generated") {
        expect(genResp.tokens).toEqual([42, 43, 44, 45]);
        expect(genResp.stats.acceptance_rate).toBe(0.75);
        expect(genResp.stats.verify_batch_calls).toBe(2);
      }
      expect(progress.map((p) => p.stage)).toEqual(["decoding", "complete"]);
      expect(speculativeStatsNow()?.accepted).toBe(3);
      expect(destroyedFlags.every((fn) => fn())).toBe(true);

      // Missing draftModel returns structured error
      const missingDraft = await executeSpeculativeRpc(
        buildSpeculativeGenerateRequest({ prompt_tokens: [1], max_new_tokens: 2 }),
        { pyodide: pyodideMock, targetModel: { id: "target" } },
      );
      expect(missingDraft.type).toBe("error");
      if (missingDraft.type === "error") {
        expect(missingDraft.message).toContain("draftModel");
      }
    });
  });

  describe("T3141.1.2: embed / rerank RPC (engine/worker_rpc.py)", () => {
    it("dispatches embed and rerank via WorkerRpcController with progress and error propagation", async () => {
      const controller = {
        dispatch(msg: Record<string, unknown>) {
          if (msg.type === "embed") {
            return {
              type: "embeddings",
              epoch: 1,
              embeddings: [[0.6, 0.8]],
              dim: 2,
              count: 1,
              pooling: "mean",
              normalized: true,
              request_id: msg.request_id,
            };
          }
          if (msg.type === "rerank") {
            return {
              type: "rerank_results",
              epoch: 1,
              results: [
                { index: 1, score: 0.92, text: "best doc" },
                { index: 0, score: 0.25, text: "other doc" },
              ],
              count: 2,
              request_id: msg.request_id,
            };
          }
          return { type: "error", message: "unsupported" };
        },
      };

      const progress: CapabilityRpcProgress[] = [];
      const embedResp = await dispatchCapabilityRpc(
        buildEmbedRpcRequest({ request_id: "emb-1", texts: ["hello world"], pooling: "mean", normalize: true }),
        { controller, onProgress: (ev) => progress.push(ev) },
      );
      expect(isEmbedRpcResponse(embedResp)).toBe(true);
      if (isEmbedRpcResponse(embedResp)) {
        expect(embedResp.dim).toBe(2);
        expect(embedResp.count).toBe(1);
      }

      const rerankResp = await dispatchCapabilityRpc(
        buildRerankRpcRequest({
          request_id: "rr-1",
          mode: "cosine",
          query: "hello",
          documents: ["other doc", "best doc"],
          top_k: 2,
        }),
        { controller },
      );
      expect(isRerankRpcResponse(rerankResp)).toBe(true);
      if (isRerankRpcResponse(rerankResp)) {
        expect(rerankResp.results[0]?.index).toBe(1);
      }
      expect(progress.map((p) => p.stage)).toEqual(["validating", "dispatching", "complete"]);

      // Error propagation from Python controller
      const errResp = await executeEncoderRerankerRpc(
        buildEmbedRpcRequest({ request_id: "emb-err", texts: ["x"] }),
        { controller: { dispatch: () => ({ type: "error", message: "no encoder attached" }) } },
      );
      expect(errResp).toEqual({ type: "error", message: "no encoder attached", request_id: "emb-err" });
    });
  });

  describe("T3141.1.2: Seq2Seq RPC (engine/seq2seq.py & engine/worker_rpc.py)", () => {
    it("encodes, generates with cross-cache reuse, and resets caches", async () => {
      let resetCalled = false;
      const controller = {
        encode_seq2seq(inputIds: number[]) {
          return [[inputIds], { layers: 2 }];
        },
        generate_seq2seq(_inputIds: number[] | null, kwargs: Record<string, unknown>) {
          return {
            token_ids: [10, 20, 30],
            forced_bos_token_id: kwargs.forced_bos_token_id ?? 250012,
            reused_cross_cache: Boolean(kwargs.reuse_cross_cache),
          };
        },
        reset_seq2seq_caches() {
          resetCalled = true;
        },
      };

      const encResp = await dispatchCapabilityRpc(
        buildSeq2SeqEncodeRequest({ request_id: "s2s-1", input_ids: [5, 6, 7] }),
        { controller },
      );
      expect(isSeq2SeqRpcResponse(encResp)).toBe(true);
      expect(encResp).toEqual({
        type: "seq2seq_encoded",
        input_length: 3,
        has_cross_cache: true,
        request_id: "s2s-1",
      });

      const genResp = await dispatchCapabilityRpc(
        buildSeq2SeqGenerateRequest({
          request_id: "s2s-2",
          reuse_cross_cache: true,
          lang: "ja_XX",
          max_tokens: 16,
        }),
        { controller },
      );
      expect(genResp.type).toBe("seq2seq_generated");
      if (genResp.type === "seq2seq_generated") {
        expect(genResp.token_ids).toEqual([10, 20, 30]);
        expect(genResp.reused_cross_cache).toBe(true);
        expect(genResp.forced_bos_token_id).toBe(250012);
      }

      const resetResp = await executeSeq2SeqRpc(buildSeq2SeqResetRequest("s2s-3"), { controller });
      expect(resetResp).toEqual({ type: "seq2seq_reset_done", reset: true, request_id: "s2s-3" });
      expect(resetCalled).toBe(true);
    });
  });

  describe("T3141.1.2: Audio projectors & codecs RPC (engine/audio_projectors.py)", () => {
    it("lists projectors, projects PCM audio, and dispatches audio_codec actions", async () => {
      const pyodideMock: RpcPyodideLike = {
        pyimport(name: string) {
          expect(name).toBe("engine.audio_projectors");
          return makeTrackedProxy({
            list_audio_projectors: () => ["conformer", "whisper", "ultravox", "lfm", "qwen25_omni", "phi4"],
          }).proxy;
        },
      };

      const listResp = await dispatchCapabilityRpc(buildAudioProjectorListRequest("ap-1"), {
        pyodide: pyodideMock,
      });
      expect(isAudioProjectorRpcResponse(listResp)).toBe(true);
      if (listResp.type === "audio_projectors") {
        expect(listResp.projectors).toContain("qwen25_omni");
      }

      const controller = {
        project_audio_for_generate() {
          return [
            [0.1, 0.2],
            [0.3, 0.4],
          ];
        },
        dispatch(msg: Record<string, unknown>) {
          return { type: "audio_codec", action: msg.action, codecs: ["mimi", "snac", "xcodec2"] };
        },
      };

      const projResp = await dispatchCapabilityRpc(
        buildAudioProjectorProjectRequest({
          request_id: "ap-2",
          audio_pcm: new Float32Array([0.1, -0.1, 0.2, -0.2]),
          audio_sample_rate: 16000,
        }),
        { controller },
      );
      expect(projResp.type).toBe("audio_projected");
      if (projResp.type === "audio_projected") {
        expect(projResp.frame_count).toBe(2);
      }

      const codecResp = await executeAudioProjectorRpc(
        buildAudioCodecRpcRequest({ request_id: "ap-3", action: "list" }),
        { controller },
      );
      expect(codecResp.type).toBe("audio_codec_result");
      if (codecResp.type === "audio_codec_result") {
        expect(codecResp.action).toBe("list");
        expect(codecResp.payload.codecs).toEqual(["mimi", "snac", "xcodec2"]);
      }
    });
  });

  describe("T3141.1.2: Offline ASR RPC (Whisper / Moonshine, engine/asr.py)", () => {
    it("transcribes audio, postprocesses text, renders subtitles, and short-circuits silence", async () => {
      let silentFlag = false;
      const pyodideMock: RpcPyodideLike = {
        pyimport(name: string) {
          expect(name).toBe("engine.asr");
          return makeTrackedProxy({
            is_silent_or_noise: () => silentFlag,
            postprocess_asr_text: (text: string) => text.replace(/\bum\s+/gi, "").trim(),
            postprocess_asr_segments: (segs: Array<{ start_sec: number; end_sec: number; text: string }>) =>
              segs.map((s) => ({ ...s, text: s.text.replace(/\bum\s+/gi, "").trim() })),
            format_srt: (segs: Array<{ start_sec: number; end_sec: number; text: string }>) =>
              segs.map((s, idx) => `${idx + 1}\n00:00:00,000 --> 00:00:02,000\n${s.text}`).join("\n\n"),
            format_vtt: (segs: Array<{ start_sec: number; end_sec: number; text: string }>) =>
              `WEBVTT\n\n${segs.map((s) => `00:00:00.000 --> 00:00:02.000\n${s.text}`).join("\n\n")}`,
          }).proxy;
        },
      };

      const asrModel = {
        transcribe() {
          return {
            text: "um hello offline world",
            language: "en",
            segments: [{ start_sec: 0, end_sec: 2.0, text: "um hello offline world" }],
          };
        },
      };

      const progress: CapabilityRpcProgress[] = [];
      const resp = await dispatchCapabilityRpc(
        buildAsrTranscribeRequest({
          request_id: "asr-1",
          pcm: new Float32Array([0.2, -0.3, 0.4, -0.1]),
          sample_rate: 16000,
          architecture: "moonshine",
          language: "en",
          strip_fillers: true,
          subtitle_format: "vtt",
        }),
        { pyodide: pyodideMock, asrModel, onProgress: (ev) => progress.push(ev) },
      );

      expect(isAsrRpcResponse(resp)).toBe(true);
      expect(resp.type).toBe("asr_transcript");
      if (resp.type === "asr_transcript") {
        expect(resp.architecture).toBe("moonshine");
        expect(resp.text).toBe("hello offline world");
        expect(resp.silent).toBe(false);
        expect(resp.subtitles).toContain("WEBVTT");
        expect(resp.subtitles).toContain("hello offline world");
      }
      expect(progress.map((p) => p.stage)).toEqual(["vad", "transcribing", "postprocessing", "complete"]);
      expect(activeAsrStateNow()).toEqual({ architecture: "moonshine", lastLanguage: "en" });

      // Silence short-circuit does not even require an AsrModel
      silentFlag = true;
      const silentResp = await executeAsrRpc(
        buildAsrTranscribeRequest({
          request_id: "asr-2",
          pcm: new Float32Array([0, 0, 0, 0]),
          sample_rate: 16000,
          architecture: "whisper",
        }),
        { pyodide: pyodideMock },
      );
      expect(silentResp.type).toBe("asr_transcript");
      if (silentResp.type === "asr_transcript") {
        expect(silentResp.silent).toBe(true);
        expect(silentResp.text).toBe("");
      }

      // Subtitle formatting & status
      const srtResp = await executeAsrRpc(
        buildAsrFormatSubtitlesRequest({
          request_id: "asr-3",
          format: "srt",
          segments: [{ start_sec: 0, end_sec: 2, text: "Test line" }],
        }),
        { pyodide: pyodideMock },
      );
      expect(srtResp.type).toBe("asr_subtitles");
      if (srtResp.type === "asr_subtitles") {
        expect(srtResp.content).toContain("Test line");
      }

      const statusResp = await executeAsrRpc(buildAsrStatusRequest("asr-4"), { asrModel });
      expect(statusResp.type).toBe("asr_status");
      if (statusResp.type === "asr_status") {
        expect(statusResp.ready).toBe(true);
        expect(statusResp.architecture).toBe("whisper");
      }
    });
  });

  describe("Python RPC symbol wiring contract parity", () => {
    it("verifies every Python module and symbol invoked by src/runtime/worker/ RPC handlers exists in src/python/", () => {
      const checks: Array<{ file: string; symbols: string[] }> = [
        {
          file: "src/python/convert/lora.py",
          symbols: [
            "def parse_adapter_config(",
            "def lora_scaling(",
            "def merge_lora_weights(",
            "def merge_gguf_lora_weights(",
            "def quantize_merged_weight(",
          ],
        },
        {
          file: "src/python/engine/speculative.py",
          symbols: [
            "class SpeculativeDecoder",
            "def expected_tokens_per_round(",
            "def estimate_batch_speculative_speedup(",
          ],
        },
        {
          file: "src/python/engine/worker_rpc.py",
          symbols: [
            "class WorkerRpcController",
            "def dispatch(",
            "def encode_seq2seq(",
            "def generate_seq2seq(",
            "def reset_seq2seq_caches(",
            "def project_audio_for_generate(",
            'if cmd == "embed":',
            'if cmd == "rerank":',
            'if cmd == "audio_codec":',
          ],
        },
        {
          file: "src/python/engine/audio_projectors.py",
          symbols: ["def list_audio_projectors("],
        },
        {
          file: "src/python/engine/asr.py",
          symbols: [
            "class AsrModel",
            "def is_silent_or_noise(",
            "def postprocess_asr_text(",
            "def postprocess_asr_segments(",
            "def format_srt(",
            "def format_vtt(",
          ],
        },
      ];

      for (const { file, symbols } of checks) {
        const content = fs.readFileSync(path.join(REPO_ROOT, file), "utf8");
        for (const sym of symbols) {
          expect(content, `Missing ${sym} in ${file}`).toContain(sym);
        }
      }
    });
  });
});
