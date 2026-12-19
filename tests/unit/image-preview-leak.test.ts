// T1255: Verify image attachment alt/filename display and strict URL.createObjectURL/revokeObjectURL leak prevention.

import { afterEach, describe, expect, it, vi } from "vitest";

class FakeElement {
  id = "";
  tagName: string;
  className = "";
  textContent = "";
  title = "";
  alt = "";
  src = "";
  type = "";
  ariaLabel = "";
  hidden = false;
  value = "";
  files: FileList | null = null;
  children: FakeElement[] = [];
  classList = {
    add: () => {},
    remove: () => {},
  };
  onload: (() => void) | null = null;
  onclick: (() => void) | null = null;
  onchange: (() => void) | null = null;

  constructor(tagName: string, id = "") {
    this.tagName = tagName.toUpperCase();
    this.id = id;
  }

  set innerHTML(val: string) {
    if (val === "") this.children = [];
  }

  replaceChildren(...nodes: FakeElement[]): void {
    this.children = [...nodes];
  }

  appendChild(child: FakeElement): FakeElement {
    this.children.push(child);
    return child;
  }

  addEventListener(): void {}
  focus(): void {}
  contains(): boolean {
    return false;
  }
  querySelector(): FakeElement | null {
    return null;
  }
}

class FakeInputElement extends FakeElement {
  constructor(id = "") {
    super("input", id);
  }
}

class FakeButtonElement extends FakeElement {
  constructor(id = "") {
    super("button", id);
  }
}

class FakeSelectElement extends FakeElement {
  constructor(id = "") {
    super("select", id);
  }
}

class FakeTextAreaElement extends FakeElement {
  constructor(id = "") {
    super("textarea", id);
  }
}

class FakeProgressElement extends FakeElement {
  constructor(id = "") {
    super("progress", id);
  }
}

function setupFakeDom() {
  const elements = new Map<string, FakeElement>([
    ["chat", new FakeElement("div", "chat")],
    ["model", new FakeSelectElement("model")],
    ["prompt", new FakeTextAreaElement("prompt")],
    ["run", new FakeButtonElement("run")],
    ["status", new FakeElement("div", "status")],
    ["status-text", new FakeElement("span", "status-text")],
    ["progress", new FakeProgressElement("progress")],
    ["files", new FakeInputElement("files")],
    ["cancel-load", new FakeButtonElement("cancel-load")],
    ["vision", new FakeElement("div", "vision")],
    ["image-file", new FakeInputElement("image-file")],
    ["image-camera-file", new FakeInputElement("image-camera-file")],
    ["image-name", new FakeElement("span", "image-name")],
    ["image-clear", new FakeButtonElement("image-clear")],
    ["image-previews", new FakeElement("div", "image-previews")],
    ["image-budget", new FakeElement("span", "image-budget")],
    ["image-error", new FakeElement("span", "image-error")],
  ]);

  const pagehideHandlers: Array<() => void> = [];

  vi.stubGlobal("HTMLElement", FakeElement);
  vi.stubGlobal("HTMLInputElement", FakeInputElement);
  vi.stubGlobal("HTMLButtonElement", FakeButtonElement);
  vi.stubGlobal("HTMLSelectElement", FakeSelectElement);
  vi.stubGlobal("HTMLTextAreaElement", FakeTextAreaElement);
  vi.stubGlobal("HTMLProgressElement", FakeProgressElement);
  vi.stubGlobal("document", {
    activeElement: null,
    getElementById: (id: string) => elements.get(id) ?? null,
    createElement: (tag: string) => new FakeElement(tag),
    querySelector: () => null,
    addEventListener: () => {},
  });
  vi.stubGlobal("window", {
    addEventListener: (event: string, fn: () => void) => {
      if (event === "pagehide") pagehideHandlers.push(fn);
    },
  });

  const activeUrls = new Set<string>();
  const createdUrls: string[] = [];
  const revokedUrls: string[] = [];
  let seq = 0;

  vi.spyOn(URL, "createObjectURL").mockImplementation(() => {
    seq += 1;
    const url = `blob:test-${seq}`;
    activeUrls.add(url);
    createdUrls.push(url);
    return url;
  });
  vi.spyOn(URL, "revokeObjectURL").mockImplementation((url: string) => {
    activeUrls.delete(url);
    revokedUrls.push(url);
  });

  return { elements, activeUrls, createdUrls, revokedUrls, pagehideHandlers };
}

function collectImgs(root: FakeElement): FakeElement[] {
  const out: FakeElement[] = [];
  for (const child of root.children) {
    if (child.tagName === "IMG") out.push(child);
    out.push(...collectImgs(child));
  }
  return out;
}

function collectNames(root: FakeElement): FakeElement[] {
  const out: FakeElement[] = [];
  for (const child of root.children) {
    if (child.className === "image-thumb-name") out.push(child);
    out.push(...collectNames(child));
  }
  return out;
}

describe("image attachment alt/filename display and ObjectURL leak prevention (T1255)", () => {
  afterEach(() => {
    vi.restoreAllMocks();
    vi.unstubAllGlobals();
    vi.resetModules();
  });

  it("renders alt text and filename (with fallback for unnamed clipboard blobs) and revokes every ObjectURL on remove/clear", async () => {
    const env = setupFakeDom();
    const mod = await import("../../src/page/image.ts");

    const img1 = new File([new Uint8Array([1, 2, 3])], "receipt-2026.png", { type: "image/png" });
    const unnamed = new File([new Uint8Array([4, 5, 6])], "   ", { type: "image/jpeg" });

    const res = mod.addAttachmentFiles([img1, unnamed]);
    expect(res.added).toBe(2);
    expect(res.errors).toEqual([]);
    expect(mod.getActivePreviewUrlCount()).toBe(2);
    expect(env.activeUrls.size).toBe(2);

    const previews = env.elements.get("image-previews");
    expect(previews).toBeDefined();
    if (!previews) return;

    const imgs = collectImgs(previews);
    expect(imgs.map((el) => el.alt)).toEqual(["receipt-2026.png", "image-2"]);

    const names = collectNames(previews);
    expect(names.map((el) => el.textContent)).toEqual(["receipt-2026.png", "image-2"]);
    expect(names.map((el) => el.title)).toEqual(["receipt-2026.png", "image-2"]);

    // Reordering reuses existing object URLs without leaking new ones
    mod.moveAttachment(0, 1);
    expect(env.createdUrls.length).toBe(2);
    expect(mod.getActivePreviewUrlCount()).toBe(2);

    // Removing one attachment revokes exactly its object URL
    mod.removeAttachmentAt(0);
    expect(mod.getActivePreviewUrlCount()).toBe(1);
    expect(env.activeUrls.size).toBe(1);
    expect(env.revokedUrls.length).toBe(1);

    // Clearing all revokes the remaining object URL and resets camera input
    const cam = env.elements.get("image-camera-file");
    if (cam) cam.value = "C:\\fakepath\\cam.jpg";
    mod.clearImage();
    expect(mod.getActivePreviewUrlCount()).toBe(0);
    expect(env.activeUrls.size).toBe(0);
    expect(env.revokedUrls.length).toBe(env.createdUrls.length);
    expect(cam?.value).toBe("");
  });

  it("revokes all active preview URLs on window pagehide", async () => {
    const env = setupFakeDom();
    const mod = await import("../../src/page/image.ts");

    const img = new File([new Uint8Array([9, 8, 7])], "photo.webp", { type: "image/webp" });
    mod.addAttachmentFiles([img]);
    expect(mod.getActivePreviewUrlCount()).toBe(1);
    expect(env.activeUrls.size).toBe(1);

    expect(env.pagehideHandlers.length).toBeGreaterThan(0);
    for (const handler of env.pagehideHandlers) {
      handler();
    }
    expect(mod.getActivePreviewUrlCount()).toBe(0);
    expect(env.activeUrls.size).toBe(0);
  });
});
