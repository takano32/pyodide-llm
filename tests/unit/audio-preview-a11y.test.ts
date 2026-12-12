// T1252: Accessibility tests for audio attachment preview player (44px tap targets & keyboard controls).

import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { describe, expect, it } from "vitest";
import {
  AUDIO_PREVIEW_MIN_TAP_PX,
  AUDIO_SEEK_STEP_SECONDS,
  handleAudioPreviewKeydown,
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
});
