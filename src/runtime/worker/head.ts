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

const hfResolveUrl = (repo: string, revision: string, file: string) =>
  `https://huggingface.co/${repo}/resolve/${revision}/${file}`;

/** Fetch head weights (and optional JSON config) from Hugging Face. */
export async function fetchHead(
  source: HeadSource,
  fetchFn: typeof fetch = fetch,
  signal?: AbortSignal,
): Promise<FetchedHead> {
  const { repo, revision, head } = source;
  const weightsRes = await fetchFn(hfResolveUrl(repo, revision, head.file), { signal });
  if (!weightsRes.ok) {
    throw new Error(`Fetching head weights ${head.file} failed (${weightsRes.status})`);
  }
  const bytes = new Uint8Array(await weightsRes.arrayBuffer());

  let config: Record<string, unknown> | undefined;
  if (head.config) {
    const cfgRes = await fetchFn(hfResolveUrl(repo, revision, head.config), { signal });
    if (!cfgRes.ok) {
      throw new Error(`Fetching head config ${head.config} failed (${cfgRes.status})`);
    }
    const raw: unknown = await cfgRes.json();
    if (typeof raw === "object" && raw !== null && !Array.isArray(raw)) config = Object.fromEntries(Object.entries(raw));
  }

  return {
    bytes,
    meta: { file: head.file, bytes: bytes.byteLength, ...(config ? { config } : {}) },
  };
}
