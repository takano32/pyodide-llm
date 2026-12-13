import { afterEach, describe, expect, it, vi } from "vitest";
import {
  computeContextMeterState,
  computePreSendContextMeterState,
  DEFAULT_IMAGE_BASE_TOKENS,
  DEFAULT_IMAGE_TILE_TOKENS,
  DEFAULT_MAX_IMAGE_TILES,
  DEFAULT_UNKNOWN_IMAGE_TOKENS,
  estimateAttachedImagesTokens,
  estimateImageTokens,
  estimatePreSendTokens,
  mountContextMeterUI,
} from "../../src/page/context-meter.ts";

class MockClassList {
  private readonly classes = new Set<string>();
  toggle(name: string, force?: boolean): boolean {
    if (force === undefined) {
      if (this.classes.has(name)) {
        this.classes.delete(name);
        return false;
      }
      this.classes.add(name);
      return true;
    }
    if (force) {
      this.classes.add(name);
      return true;
    }
    this.classes.delete(name);
    return false;
  }
  contains(name: string): boolean {
    return this.classes.has(name);
  }
}

class MockHTMLElement {
  hidden = true;
  title = "";
  textContent = "";
  readonly style: { width: string } = { width: "" };
  readonly classList = new MockClassList();
  private readonly attrs = new Map<string, string>();
  setAttribute(name: string, value: string): void {
    this.attrs.set(name, value);
  }
  getAttribute(name: string): string | null {
    return this.attrs.get(name) ?? null;
  }
}

describe("T2881: pre-send image token estimation in #context-meter", () => {
  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it("estimates single-image tokens from dimensions, tile budget, and unknown-dimension fallback", () => {
    expect(estimateImageTokens()).toBe(DEFAULT_UNKNOWN_IMAGE_TOKENS);
    expect(estimateImageTokens({})).toBe(DEFAULT_UNKNOWN_IMAGE_TOKENS);
    expect(estimateImageTokens({ width: 0, height: 512 })).toBe(DEFAULT_UNKNOWN_IMAGE_TOKENS);
    expect(estimateImageTokens({ width: -100, height: 512 })).toBe(DEFAULT_UNKNOWN_IMAGE_TOKENS);
    expect(estimateImageTokens({ width: Number.NaN, height: 512 })).toBe(DEFAULT_UNKNOWN_IMAGE_TOKENS);

    // 512x512 -> 1 tile (85 + 170 = 255)
    expect(estimateImageTokens({ width: 512, height: 512 })).toBe(
      DEFAULT_IMAGE_BASE_TOKENS + DEFAULT_IMAGE_TILE_TOKENS,
    );

    // 1024x1024 -> 2x2 = 4 tiles (85 + 4 * 170 = 765)
    expect(estimateImageTokens({ width: 1024, height: 1024 })).toBe(
      DEFAULT_IMAGE_BASE_TOKENS + 4 * DEFAULT_IMAGE_TILE_TOKENS,
    );

    // 1920x1080 -> ceil(1920/512)=4 * ceil(1080/512)=3 = 12 tiles
    expect(estimateImageTokens({ width: 1920, height: 1080 })).toBe(
      DEFAULT_IMAGE_BASE_TOKENS + 12 * DEFAULT_IMAGE_TILE_TOKENS,
    );

    // Ultra-large 4096x4096 is capped at DEFAULT_MAX_IMAGE_TILES (16)
    expect(estimateImageTokens({ width: 4096, height: 4096 })).toBe(
      DEFAULT_IMAGE_BASE_TOKENS + DEFAULT_MAX_IMAGE_TILES * DEFAULT_IMAGE_TILE_TOKENS,
    );
  });

  it("estimates attached image tokens by count or dimension array and ignores non-positive counts", () => {
    expect(estimateAttachedImagesTokens(0)).toBe(0);
    expect(estimateAttachedImagesTokens(-3)).toBe(0);
    expect(estimateAttachedImagesTokens(Number.NaN)).toBe(0);
    expect(estimateAttachedImagesTokens(2)).toBe(2 * DEFAULT_UNKNOWN_IMAGE_TOKENS);
    expect(
      estimateAttachedImagesTokens([{ width: 512, height: 512 }, { width: 1024, height: 1024 }]),
    ).toBe(255 + 765);
  });

  it("combines history, draft text, and attached images in estimatePreSendTokens", () => {
    const est = estimatePreSendTokens("Describe these images.", [{ width: 512, height: 512 }, {}], 1000);
    expect(est.historyTokens).toBe(1000);
    expect(est.textTokens).toBeGreaterThan(0);
    expect(est.imageCount).toBe(2);
    expect(est.imageTokens).toBe(255 + DEFAULT_UNKNOWN_IMAGE_TOKENS);
    expect(est.totalTokens).toBe(est.historyTokens + est.textTokens + est.imageTokens);

    // Negative/NaN historyTokens clamps safely to 0
    const clamped = estimatePreSendTokens("", 0, -50);
    expect(clamped).toEqual({
      textTokens: 0,
      imageTokens: 0,
      imageCount: 0,
      historyTokens: 0,
      totalTokens: 0,
    });
  });

  it("reflects attached image tokens in computePreSendContextMeterState label, tooltip, and 85% warning", () => {
    const state = computePreSendContextMeterState({
      text: "Compare the two screenshots.",
      historyTokens: 2800,
      images: [{ width: 1024, height: 1024 }], // 765 tokens -> 2800 + 7 + 765 = 3572 / 4096 (~87%)
      max: 4096,
    });
    expect(state.imageCount).toBe(1);
    expect(state.imageTokens).toBe(765);
    expect(state.used).toBeGreaterThanOrEqual(3570);
    expect(state.warning).toBe(true);
    expect(state.label).toContain("1 img ~765 tok");
    expect(state.tooltip).toContain("Includes ~765 estimated tokens for 1 attached image.");

    // Hybrid memory mode also preserves image attachment breakdown
    const hybridState = computeContextMeterState(
      2000,
      4096,
      { totalLayers: 32, attendingLayers: 8, kvBytes: 12 * 1024 * 1024 },
      { imageCount: 2, imageTokens: 512 },
    );
    expect(hybridState.isHybrid).toBe(true);
    expect(hybridState.label).toContain("KV 12.0 MiB, 2 img ~512 tok");
    expect(hybridState.tooltip).toContain("Includes ~512 estimated tokens for 2 attached images.");
  });

  it("updates #context-meter DOM attributes and warning class via mountContextMeterUI().updatePreSend", () => {
    const container = new MockHTMLElement();
    const bar = new MockHTMLElement();
    const labelEl = new MockHTMLElement();
    const toastEl = new MockHTMLElement();

    const elements = new Map<string, MockHTMLElement>([
      ["context-meter", container],
      ["context-meter-bar", bar],
      ["context-meter-label", labelEl],
      ["context-toast", toastEl],
    ]);

    vi.stubGlobal("HTMLElement", MockHTMLElement);
    vi.stubGlobal("document", {
      getElementById: (id: string) => elements.get(id) ?? null,
    });

    const meter = mountContextMeterUI();
    const state = meter.updatePreSend({
      text: "What is shown in these photos?",
      historyTokens: 2500,
      images: [
        { width: 1024, height: 1024 },
        { width: 1024, height: 1024 },
      ],
      max: 4096,
    });

    expect(container.hidden).toBe(false);
    expect(container.classList.contains("ctx-warn")).toBe(true);
    expect(container.title).toContain("2 attached images");
    expect(bar.getAttribute("aria-valuenow")).toBe(String(state.used));
    expect(bar.getAttribute("aria-valuemax")).toBe("4096");
    expect(bar.style.width).toBe(`${state.percent}%`);
    expect(labelEl.textContent).toContain("2 img ~1,530 tok");
  });
});
