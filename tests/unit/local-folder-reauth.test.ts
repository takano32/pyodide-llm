// tests/unit/local-folder-reauth.test.ts (T1314):
// Local folder FileSystemDirectoryHandle permission expiration, re-request, and mid-read recovery.
import { describe, expect, it } from "vitest";
import {
  type DirectoryPermissionState,
  type PermissionedDirectoryHandle,
  ensureDirectoryReadPermission,
  readDirectoryWithReauth,
} from "../../src/page/local-loader.ts";

describe("T1314 local folder permission re-request handling", () => {
  it("skips requestPermission when read permission is already granted", async () => {
    let requested = 0;
    const handle: PermissionedDirectoryHandle = {
      name: "qwen-local",
      queryPermission: async () => "granted",
      requestPermission: async () => {
        requested += 1;
        return "granted";
      },
    };
    const res = await ensureDirectoryReadPermission(handle);
    expect(res.ok).toBe(true);
    expect(res.requested).toBe(false);
    expect(requested).toBe(0);
  });

  it("re-requests permission after reload expiration (prompt -> granted)", async () => {
    let state: DirectoryPermissionState = "prompt";
    const handle: PermissionedDirectoryHandle = {
      name: "llama-local",
      queryPermission: async () => state,
      requestPermission: async () => {
        state = "granted";
        return state;
      },
    };
    const res = await ensureDirectoryReadPermission(handle);
    expect(res.ok).toBe(true);
    expect(res.requested).toBe(true);
    expect(res.state).toBe("granted");
  });

  it("surfaces user-gesture requirement when requestPermission throws SecurityError", async () => {
    const handle: PermissionedDirectoryHandle = {
      name: "gemma-local",
      queryPermission: async () => "prompt",
      requestPermission: async () => {
        throw Object.assign(new Error("User activation is required"), { name: "SecurityError" });
      },
    };
    const res = await ensureDirectoryReadPermission(handle);
    expect(res.ok).toBe(false);
    expect(res.needsUserGesture).toBe(true);
    expect(res.message).toContain("gemma-local");
  });

  it("retries once and recovers when permission is revoked mid-read", async () => {
    let state: DirectoryPermissionState = "granted";
    let attempts = 0;
    const handle: PermissionedDirectoryHandle = {
      name: "revoked-dir",
      queryPermission: async () => state,
      requestPermission: async () => {
        state = "granted";
        return "granted";
      },
    };

    const outcome = await readDirectoryWithReauth(handle, async () => {
      attempts += 1;
      if (attempts === 1) {
        state = "prompt";
        throw Object.assign(new Error("Permission revoked"), { name: "NotAllowedError" });
      }
      return ["config.json", "model.safetensors"];
    });

    expect(outcome.ok).toBe(true);
    if (outcome.ok) {
      expect(outcome.value).toEqual(["config.json", "model.safetensors"]);
    }
    expect(attempts).toBe(2);
  });
});
