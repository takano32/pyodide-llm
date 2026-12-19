// T1252: Accessibility tests for audio attachment preview player (44px tap targets & keyboard controls).

import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { describe, expect, it } from "vitest";
import {
  AUDIO_PREVIEW_MIN_TAP_PX,
  AUDIO_SEEK_STEP_SECONDS,
  disposeAudioInputUI,
  handleAudioPreviewKeydown,
  mountAudioInputUI,
} from "../../src/page/audio.ts";

describe("audio preview player keyboard controls & tap target a11y (T1252)", () => {
  it("toggles play/pause on Space and Enter", () => {
    const play = handleAudioPreviewKeydown(" ", 4.5, 30, false);
    expect(play).toEqual({ handled: true, action: "toggle", playing: true, seekSec: 4.5 });

    const pause = handleAudioPreviewKeydown("Spacebar", 4.5, 30, true);
    expect(pause).toEqual({ handled: true, action: "toggle", playing: false, seekSec: 4.5 });

    const enterToggle = handleAudioPreviewKeydown("Enter", 10, 30, true);
    expect(enterToggle).toEqual({ handled: true, action: "toggle", playing: false, seekSec: 10 });
  });

  it("seeks with ArrowLeft/ArrowRight/Home/End clamped to [0, duration]", () => {
    const back = handleAudioPreviewKeydown("ArrowLeft", 12, 30, true);
    expect(back).toEqual({
      handled: true,
      action: "seek",
      playing: true,
      seekSec: 12 - AUDIO_SEEK_STEP_SECONDS,
    });

    const clampStart = handleAudioPreviewKeydown("ArrowLeft", 2, 30, false);
    expect(clampStart.seekSec).toBe(0);

    const forward = handleAudioPreviewKeydown("ArrowRight", 28, 30, true);
    expect(forward.seekSec).toBe(30);

    expect(handleAudioPreviewKeydown("Home", 15, 30, false).seekSec).toBe(0);
    expect(handleAudioPreviewKeydown("End", 15, 30, false).seekSec).toBe(30);

    const ignored = handleAudioPreviewKeydown("Escape", 5, 30, true);
    expect(ignored.handled).toBe(false);
    expect(ignored.action).toBe("none");
  });

  it("enforces >= 44px minimum tap area in panels.css for play, waveform seekbar, and remove controls", () => {
    expect(AUDIO_PREVIEW_MIN_TAP_PX).toBeGreaterThanOrEqual(44);
    const css = readFileSync(resolve(process.cwd(), "src/styles/chat/panels.css"), "utf-8");
    expect(css).toMatch(/\.audio-play-btn\s*\{[^}]*min-width:\s*44px[^}]*min-height:\s*44px/);
    expect(css).toMatch(/\.audio-wave\s*\{[^}]*min-height:\s*44px/);
    expect(css).toMatch(/\.audio-remove-btn\s*\{[^}]*min-width:\s*44px[^}]*min-height:\s*44px/);
  });

  it("wires AbortController { signal } to all audio.ts listeners and cleans up on dispose/re-mount (T3158.1.2)", () => {
    const audioSrc = readFileSync(resolve(process.cwd(), "src/page/audio.ts"), "utf-8");
    const addCalls = audioSrc.match(/\.addEventListener\(/g) ?? [];
    const signalOpts = audioSrc.match(/,\s*\{\s*signal\s*\}/g) ?? [];
    expect(addCalls.length).toBeGreaterThanOrEqual(10);
    expect(signalOpts.length).toBe(addCalls.length);

    const capturedSignals: AbortSignal[] = [];
    const byId = new Map<string, MockNode>();

    class MockNode {
      id = "";
      tagName: string;
      className = "";
      type = "";
      accept = "";
      hidden = false;
      tabIndex = 0;
      textContent = "";
      title = "";
      value = "";
      dataset: Record<string, string> = {};
      style: Record<string, string> = {};
      parentElement: MockNode | null = null;
      children: MockNode[] = [];
      attrs = new Map<string, string>();

      constructor(tagName: string, id = "") {
        this.tagName = tagName;
        this.id = id;
        if (id) byId.set(id, this);
      }

      setAttribute(name: string, value: string): void {
        this.attrs.set(name, value);
      }
      append(...nodes: MockNode[]): void {
        for (const n of nodes) {
          n.parentElement = this;
          this.children.push(n);
          if (n.id) byId.set(n.id, n);
        }
      }
      appendChild(n: MockNode): MockNode {
        this.append(n);
        return n;
      }
      insertBefore(n: MockNode): MockNode {
        this.append(n);
        return n;
      }
      replaceChildren(...nodes: MockNode[]): void {
        this.children = [];
        this.append(...nodes);
      }
      remove(): void {
        if (this.id) byId.delete(this.id);
        if (this.parentElement) {
          this.parentElement.children = this.parentElement.children.filter((c) => c !== this);
          this.parentElement = null;
        }
      }
      addEventListener(_type: string, _fn: unknown, opts?: { signal?: AbortSignal }): void {
        if (opts?.signal) capturedSignals.push(opts.signal);
      }
    }

    const footer = new MockNode("footer", "footer");
    const composer = new MockNode("form", "composer");
    footer.append(composer);

    const prevDocument = globalThis.document;
    const prevWindow = globalThis.window;

    Object.defineProperty(globalThis, "document", {
      value: {
        hidden: false,
        getElementById: (id: string) => byId.get(id) ?? null,
        createElement: (tag: string) => new MockNode(tag),
        addEventListener: (_type: string, _fn: unknown, opts?: { signal?: AbortSignal }) => {
          if (opts?.signal) capturedSignals.push(opts.signal);
        },
      },
      configurable: true,
    });
    Object.defineProperty(globalThis, "window", {
      value: {
        setTimeout: globalThis.setTimeout.bind(globalThis),
        clearTimeout: globalThis.clearTimeout.bind(globalThis),
        setInterval: globalThis.setInterval.bind(globalThis),
        clearInterval: globalThis.clearInterval.bind(globalThis),
        addEventListener: (_type: string, _fn: unknown, opts?: { signal?: AbortSignal }) => {
          if (opts?.signal) capturedSignals.push(opts.signal);
        },
      },
      configurable: true,
    });

    try {
      const dispose1 = mountAudioInputUI();
      expect(capturedSignals).toHaveLength(addCalls.length);
      const firstSignal = capturedSignals[0];
      expect(firstSignal?.aborted).toBe(false);
      expect(byId.has("audio-attach-bar")).toBe(true);

      dispose1();
      expect(firstSignal?.aborted).toBe(true);
      expect(byId.has("audio-attach-bar")).toBe(false);

      // Re-mount creates a fresh non-aborted AbortController and disposeAudioInputUI aborts it
      capturedSignals.length = 0;
      mountAudioInputUI();
      expect(capturedSignals).toHaveLength(addCalls.length);
      const secondSignal = capturedSignals[0];
      expect(secondSignal?.aborted).toBe(false);
      expect(secondSignal).not.toBe(firstSignal);

      disposeAudioInputUI();
      expect(secondSignal?.aborted).toBe(true);
      expect(byId.has("audio-attach-bar")).toBe(false);
    } finally {
      disposeAudioInputUI();
      Object.defineProperty(globalThis, "document", { value: prevDocument, configurable: true });
      Object.defineProperty(globalThis, "window", { value: prevWindow, configurable: true });
    }
  });
});
