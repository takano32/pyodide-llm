// tests/gpu/video-vision-check.ts (T887.3): Contract tests for MP4/WebM video frame extraction (src/page/image.ts)
// and Python engine/video.py + engine/mmproj.py generate_with_video() progress & cancellation hooks.
import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";

// 1. Provide a minimal DOM + URL mock so src/page/image.ts can be imported and tested in Node.
class MockElement {
  hidden = true;
  value = "";
  files: unknown = null;
  textContent = "";
  onchange: unknown = null;
  onclick: unknown = null;
  addEventListener() {}
}
for (const name of [
  "HTMLButtonElement",
  "HTMLElement",
  "HTMLInputElement",
  "HTMLProgressElement",
  "HTMLSelectElement",
  "HTMLTextAreaElement",
]) {
  (globalThis as Record<string, unknown>)[name] = MockElement;
}
const elements: Record<string, MockElement> = {};

const revokedUrls: string[] = [];
const seekedTimes: number[] = [];
let nextUrlId = 1;

const origCreateObjectURL = URL.createObjectURL;
const origRevokeObjectURL = URL.revokeObjectURL;
URL.createObjectURL = () => `blob:mock-${nextUrlId++}`;
URL.revokeObjectURL = (url: string) => {
  revokedUrls.push(url);
};

class MockVideoElement {
  muted = false;
  playsInline = false;
  preload = "";
  videoWidth = 1920;
  videoHeight = 1080;
  duration = 12.0;
  private _src = "";
  private _currentTime = 0;
  private listeners = new Map<string, Set<() => void>>();

  addEventListener(type: string, cb: () => void) {
    let set = this.listeners.get(type);
    if (!set) {
      set = new Set();
      this.listeners.set(type, set);
    }
    set.add(cb);
  }
  removeEventListener(type: string, cb: () => void) {
    this.listeners.get(type)?.delete(cb);
  }
  private emit(type: string) {
    for (const cb of [...(this.listeners.get(type) ?? [])]) cb();
  }
  get src() {
    return this._src;
  }
  set src(val: string) {
    this._src = val;
    if (val) queueMicrotask(() => this.emit("loadeddata"));
  }
  get currentTime() {
    return this._currentTime;
  }
  set currentTime(t: number) {
    this._currentTime = t;
    seekedTimes.push(t);
    queueMicrotask(() => this.emit("seeked"));
  }
}

class MockCanvasElement {
  width = 0;
  height = 0;
  private drawCount = 0;
  getContext(kind: string) {
    if (kind !== "2d") return null;
    return {
      drawImage: () => {
        this.drawCount++;
      },
      getImageData: (_x: number, _y: number, w: number, h: number) => {
        const data = new Uint8ClampedArray(w * h * 4);
        data.fill(this.drawCount * 17);
        return { data };
      },
    };
  }
}

(globalThis as Record<string, unknown>).document = {
  querySelector() { return null; },
  getElementById(id: string) {
    return elements[id] ?? (elements[id] = new MockElement());
  },
  createElement(tag: string) {
    if (tag === "video") return new MockVideoElement();
    if (tag === "canvas") return new MockCanvasElement();
    throw new Error(`Unexpected tag: ${tag}`);
  },
};

const {
  DEFAULT_MAX_VIDEO_FRAMES,
  computeVideoSampleTimestamps,
  decodeVideoFrames,
  isVideoFile,
} = await import("../../src/page/image.ts");

try {
  // 2. Pure helper checks
  assert.equal(isVideoFile({ type: "video/mp4", name: "clip.mp4" }), true);
  assert.equal(isVideoFile({ type: "video/webm", name: "demo.webm" }), true);
  assert.equal(isVideoFile({ type: "", name: "sample.MP4" }), true);
  assert.equal(isVideoFile({ type: "image/png", name: "photo.png" }), false);

  assert.deepEqual(computeVideoSampleTimestamps(0, 8), [0]);
  assert.deepEqual(computeVideoSampleTimestamps(Number.NaN, 8), [0]);
  const shortTs = computeVideoSampleTimestamps(1.2, 8);
  assert.equal(shortTs.length, 2);
  assert.equal(shortTs[0], 0);
  const longTs = computeVideoSampleTimestamps(20, DEFAULT_MAX_VIDEO_FRAMES);
  assert.equal(longTs.length, DEFAULT_MAX_VIDEO_FRAMES);
  assert.equal(longTs[0], 0);
  assert.ok(longTs[longTs.length - 1] > 19.9 && longTs[longTs.length - 1] < 20);

  // 3. <video> + <canvas> frame extraction test
  const fakeFile = new File([new Uint8Array([0, 1, 2, 3])], "clip.mp4", { type: "video/mp4" });
  const extracted = await decodeVideoFrames(fakeFile, 6);
  assert.equal(extracted.width, 768, "1920px wide video should scale down to MAX_IMAGE_SIDE=768");
  assert.equal(extracted.height, 432, "1080px tall video should preserve 16:9 aspect ratio");
  assert.equal(extracted.frames.length, 6);
  assert.equal(seekedTimes.length, 6);
  for (const frame of extracted.frames) {
    assert.equal(frame.byteLength, 768 * 432 * 4);
  }
  assert.equal(revokedUrls.length, 1, "object URL must be revoked in finally");
} finally {
  URL.createObjectURL = origCreateObjectURL;
  URL.revokeObjectURL = origRevokeObjectURL;
}

// 4. Python engine/video.py + engine/mmproj.py generate_with_video progress & cancel parity
const pyScript = `
import json, sys
import numpy as np
sys.path.insert(0, "src/python")
sys.path.insert(0, ".")
sys.path.insert(0, "tests")
from engine.mmproj import generate_with_video
from tests.unit.test_t284 import _make_mmproj_gguf

gguf_bytes = _make_mmproj_gguf(proj_dim=16)
rng = np.random.default_rng(77)
w, h = 16, 16
frames = [rng.integers(0, 256, size=(h, w, 4), dtype=np.uint8).tobytes() for _ in range(6)]

class FakeTokenizer:
    def encode(self, text, specials=()):
        return [1, 2]
    def decode(self, prev, tok, bos=1):
        return f"v{tok} ".encode("utf-8")

class FakeSampler:
    def drawing(self, sampling, rng, breakers=()):
        return lambda logits, history, written: int(np.argmax(logits))

class FakeModel:
    def __init__(self):
        self.seq_len = 128
        self.bos = 1
        self.eos = 99
        self.stop_tokens = (99,)
        self.specials = ()
        self.tokenizer = FakeTokenizer()
        self.sampler = FakeSampler()
        self.stats = {}
        self.vis_tokens = 0
    def forward(self, tok, pos, need_logits=True):
        if not need_logits:
            return None
        out = np.zeros(32, dtype=np.float32)
        out[5] = 3.0
        return out
    def forward_embeddings(self, embs, pos=0, need_logits=True):
        self.vis_tokens = len(embs)
        if not need_logits:
            return None
        out = np.zeros(32, dtype=np.float32)
        out[5] = 3.0
        return out

progress = []
m = FakeModel()
text = "".join(
    generate_with_video(
        m,
        "Describe this video",
        frames,
        w,
        h,
        gguf_bytes,
        max_frames=4,
        steps=2,
        seed=1,
        on_progress=lambda d, t: progress.append([d, t]),
    )
)
assert progress == [[1, 2], [2, 2]], f"unexpected progress: {progress}"
assert m.vis_tokens > 0 and len(text) > 0

cancelled = False
try:
    list(
        generate_with_video(
            FakeModel(),
            "Describe",
            frames,
            w,
            h,
            gguf_bytes,
            max_frames=4,
            steps=2,
            should_cancel=lambda: True,
        )
    )
except InterruptedError:
    cancelled = True
assert cancelled, "should_cancel must raise InterruptedError"
print(json.dumps({"progress": progress, "vis_tokens": m.vis_tokens, "text": text, "cancelled": cancelled}))
`;

const pyOut = JSON.parse(execFileSync("python3", ["-c", pyScript], { encoding: "utf8" }));
assert.deepEqual(pyOut.progress, [[1, 2], [2, 2]]);
assert.equal(pyOut.cancelled, true);

console.log(
  `video-vision-check: ok (MP4/WebM 1920x1080->768x432 6 frames extracted, URL revoked, Python generate_with_video progress=${JSON.stringify(pyOut.progress)} & cancel ok)`,
);
