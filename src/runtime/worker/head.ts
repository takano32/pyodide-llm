// worker/head.ts (T321): fetch an auxiliary model head file (e.g. joint_head.safetensors, 243 MB BF16) and optional
// JSON config from Hugging Face so it can be stored alongside model.bin in OPFS / Cache API.
import type { KeptHead } from "../kept/place.ts";

export type HeadSource = {
  repo: string;
  revision: string;
  head: { file: string; config?: string };
};

export type FetchedHead = {
  bytes: Uint8Array<ArrayBuffer>;
  meta: KeptHead;
};

export type FetchHeadOptions = {
  maxBytes?: number;
};

export const MAX_HEAD_BYTES = 1024 * 1024 * 1024;

function requireSafeRepo(repo: string): string {
  const trimmed = repo.trim();
  const parts = trimmed.split("/");
  if (
    parts.length !== 2 ||
    parts.some((p) => p.length === 0 || p === "." || p === ".." || /[\s\\?#]/.test(p))
  ) {
    throw new Error(`Invalid Hugging Face repo identifier: ${repo}`);
  }
  return `${encodeURIComponent(parts[0])}/${encodeURIComponent(parts[1])}`;
}

function requireSafeRevision(revision: string): string {
  const trimmed = revision.trim();
  if (
    trimmed.length === 0 ||
    trimmed === "." ||
    trimmed === ".." ||
    /[\s/\\?#]/.test(trimmed)
  ) {
    throw new Error(`Invalid Hugging Face revision: ${revision}`);
  }
  return encodeURIComponent(trimmed);
}

function requireSafeFilePath(file: string, label: string): string {
  const trimmed = file.trim();
  if (trimmed.length === 0 || trimmed.startsWith("/") || /[\\?#]/.test(trimmed)) {
    throw new Error(`Invalid ${label} path: ${file}`);
  }
  const segments = trimmed.split("/");
  if (segments.some((seg) => seg.length === 0 || seg === "." || seg === "..")) {
    throw new Error(`Invalid ${label} path: ${file}`);
  }
  return segments.map((seg) => encodeURIComponent(seg)).join("/");
}

async function cancelBodySafely(res: Response): Promise<void> {
  if (!res.body) return;
  try {
    await res.body.cancel();
  } catch (err) {
    // Ignore body cancellation errors when the stream is already closed or locked.
    if (err === undefined) return;
  }
}

export function hfResolveUrl(repo: string, revision: string, file: string): string {
  return `https://huggingface.co/${requireSafeRepo(repo)}/resolve/${requireSafeRevision(revision)}/${requireSafeFilePath(file, "head file")}`;
}

/** Fetch head weights (and optional JSON config) from Hugging Face. */
export async function fetchHead(
  source: HeadSource,
  fetchFn: typeof fetch = fetch,
  signal?: AbortSignal,
  options?: FetchHeadOptions,
): Promise<FetchedHead> {
  const { repo, revision, head } = source;
  const maxBytes = options?.maxBytes ?? MAX_HEAD_BYTES;
  if (!Number.isInteger(maxBytes) || maxBytes < 1) {
    throw new Error(`maxBytes must be a positive integer, got ${maxBytes}`);
  }
  if (signal?.aborted) {
    throw new Error(`Fetching head weights ${head.file} aborted`);
  }

  const weightsUrl = hfResolveUrl(repo, revision, head.file);
  const configUrl = head.config !== undefined ? hfResolveUrl(repo, revision, head.config) : undefined;

  const weightsRes = await fetchFn(weightsUrl, { signal });
  if (!weightsRes.ok) {
    await cancelBodySafely(weightsRes);
    throw new Error(`Fetching head weights ${head.file} failed (${weightsRes.status})`);
  }

  const declaredLength = weightsRes.headers.get("content-length");
  if (declaredLength !== null && /^\d+$/.test(declaredLength.trim())) {
    const expectedBytes = Number(declaredLength.trim());
    if (expectedBytes > maxBytes) {
      await cancelBodySafely(weightsRes);
      throw new Error(`Head weights ${head.file} (${expectedBytes} bytes) exceeds limit (${maxBytes} bytes)`);
    }
  }

  const bytes = new Uint8Array(await weightsRes.arrayBuffer());
  if (bytes.byteLength === 0) {
    throw new Error(`Head weights ${head.file} is empty (0 bytes)`);
  }
  if (bytes.byteLength > maxBytes) {
    throw new Error(`Head weights ${head.file} (${bytes.byteLength} bytes) exceeds limit (${maxBytes} bytes)`);
  }

  let config: Record<string, unknown> | undefined;
  if (configUrl !== undefined && head.config !== undefined) {
    if (signal?.aborted) {
      throw new Error(`Fetching head config ${head.config} aborted`);
    }
    const cfgRes = await fetchFn(configUrl, { signal });
    if (!cfgRes.ok) {
      await cancelBodySafely(cfgRes);
      throw new Error(`Fetching head config ${head.config} failed (${cfgRes.status})`);
    }
    let raw: unknown;
    try {
      raw = await cfgRes.json();
    } catch (err) {
      const detail = err instanceof Error ? err.message : String(err);
      throw new Error(`Invalid JSON in head config ${head.config}: ${detail}`);
    }
    if (typeof raw !== "object" || raw === null || Array.isArray(raw)) {
      throw new Error(`Head config ${head.config} must be a JSON object`);
    }
    config = Object.fromEntries(Object.entries(raw));
  }

  return {
    bytes,
    meta: { file: head.file, bytes: bytes.byteLength, ...(config ? { config } : {}) },
  };
}
