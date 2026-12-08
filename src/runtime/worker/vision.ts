// worker/vision.ts (T284): lazy fetch + Cache API caching of a model's mmproj GGUF vision tower (e.g. Bonsai 2 27B's
// 0.63 GB Ternary-Bonsai-2-27B-mmproj-Q8_0.gguf) and multimodal generation through engine/mmproj.py.
import { pyodide } from "./runtime.ts";
import { pythonBuffer } from "./weights.ts";
import type { ImageInput, Mmproj, Sampled, Status } from "../contracts/messages.ts";
import type { Answering, Proxy } from "../contracts/python.ts";

const MMPROJ_CACHE = "pyodide-llm-mmproj";
let cachedMmprojUrl = "";
let cachedMmprojBytes: Uint8Array<ArrayBuffer> | null = null;

export function clearMmprojCache() {
  cachedMmprojUrl = "";
  cachedMmprojBytes = null;
}

async function fetchMmproj(spec: Mmproj, signal?: AbortSignal): Promise<Uint8Array<ArrayBuffer>> {
  const url = `https://huggingface.co/${spec.repo}/resolve/${spec.revision}/${spec.file}`;
  if (cachedMmprojUrl === url && cachedMmprojBytes) return cachedMmprojBytes;

  const storage = typeof self.caches !== "undefined" ? await self.caches.open(MMPROJ_CACHE).catch((error) => { console.warn(`vision: cache open failed (${String(error)})`); return null; }) : null;
  const hit = storage ? await storage.match(url).catch((error) => { console.warn(`vision: cache match failed (${String(error)})`); return undefined; }) : undefined;
  if (hit) {
    postMessage({ type: "status", text: "Loading vision encoder from browser cache..." } satisfies Status);
    const bytes = new Uint8Array(await hit.arrayBuffer());
    cachedMmprojUrl = url;
    cachedMmprojBytes = bytes;
    return bytes;
  }

  const gb = (spec.bytes / 1e9).toFixed(2);
  postMessage({ type: "status", text: `Downloading vision encoder (${gb} GB)...` } satisfies Status);
  const response = await fetch(url, { signal });
  if (!response.ok) {
    throw new Error(`Could not fetch vision encoder (${response.status}): ${spec.file}`);
  }
  const total = Number(response.headers.get("content-length")) || spec.bytes;
  const reader = response.body?.getReader();
  let bytes: Uint8Array<ArrayBuffer>;
  if (reader) {
    bytes = new Uint8Array(new ArrayBuffer(total));
    let received = 0;
    let lastReport = performance.now();
    try {
      for (;;) {
        const { done, value } = await reader.read();
        if (done) break;
        signal?.throwIfAborted();
        if (received + value.byteLength > bytes.byteLength) {
          const grown = new Uint8Array(new ArrayBuffer(Math.max(bytes.byteLength * 2, received + value.byteLength)));
          grown.set(bytes.subarray(0, received));
          bytes = grown;
        }
        bytes.set(value, received);
        received += value.byteLength;
        const now = performance.now();
        if (now - lastReport > 250) {
          const pct = Math.min(100, Math.round((received / Math.max(total, received)) * 100));
          postMessage({ type: "status", text: `Downloading vision encoder (${pct}% of ${gb} GB)...` } satisfies Status);
          lastReport = now;
        }
      }
    } catch (error) {
      Promise.resolve(reader.cancel?.()).catch(() => {});
      throw error;
    }
    if (received < bytes.byteLength) bytes = bytes.slice(0, received);
  } else {
    bytes = new Uint8Array(await response.arrayBuffer());
  }
  if (storage) {
    await storage.put(url, new Response(bytes)).catch((error) => { console.warn(`vision: cache put failed (${String(error)})`); });
  }
  cachedMmprojUrl = url;
  cachedMmprojBytes = bytes;
  return bytes;
}

/** T284: encode an attached image with the model's mmproj vision tower and stream the answer from Python. */
export async function visionGenerate(model: Answering, prompt: string, image: ImageInput, settings: Sampled & { echo?: boolean }, signal?: AbortSignal) {
  signal?.throwIfAborted();
  const mmprojRaw = await fetchMmproj(image.mmproj, signal);
  signal?.throwIfAborted();
  postMessage({ type: "status", text: "Encoding image..." } satisfies Status);
  const proxies: Proxy[] = [];
  try {
    const mmprojBuf = pythonBuffer(mmprojRaw.byteLength);
    mmprojBuf.write(0, mmprojRaw);
    proxies.push(mmprojBuf.buffer);

    const rgbaCopy = new Uint8Array(new ArrayBuffer(image.rgba.byteLength));
    rgbaCopy.set(image.rgba);
    const rgbaBuf = pythonBuffer(rgbaCopy.byteLength);
    rgbaBuf.write(0, rgbaCopy);
    proxies.push(rgbaBuf.buffer);

    const mod = pyodide.pyimport("engine.mmproj");
    proxies.push(mod);
    const onProgress = (done: number, total: number) => {
      postMessage({ type: "status", text: `Encoding image (layer ${done}/${total})...` } satisfies Status);
    };
    const shouldCancel = () => Boolean(signal?.aborted);
    return mod.generate_with_image.callKwargs(model, prompt, rgbaBuf.buffer, image.width, image.height, mmprojBuf.buffer, {
      ...settings,
      on_progress: onProgress,
      should_cancel: shouldCancel,
    });
  } finally {
    for (const proxy of proxies) proxy.destroy();
  }
}
