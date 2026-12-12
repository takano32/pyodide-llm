// tests/unit/runtime-updated.test.ts (T1779): Unit & resilience tests for src/runtime/updated.ts.
import { describe, expect, it, vi } from "vitest";
import { Failure } from "../../src/runtime/failure.ts";
import {
  answeredGone,
  gone,
  isUpdated,
  named,
  ofThisBuild,
  type Probe,
  SLOWER,
  saidOf,
  UPDATED,
  unstarted,
  updated,
} from "../../src/runtime/updated.ts";

const ORIGIN = "https://example.test";
const BUILD_URL = `${ORIGIN}/app/_astro/worker.abc123.js`;
const HERE = { origin: ORIGIN };

describe("updated error helpers & constants", () => {
  it("constructs Failure('updated') with exact message, cause, and predicate behavior", () => {
    expect(UPDATED).toBe("The site was updated while this page was open. Reload the page to go on.");
    expect(SLOWER).toBe("the site was updated: reload for full speed");

    const cause = new Error("import failed");
    const err = updated(cause);
    expect(err).toBeInstanceOf(Error);
    expect(err).toBeInstanceOf(Failure);
    expect(err.message).toBe(UPDATED);
    expect(err.cause).toBe(cause);
    expect(isUpdated(err)).toBe(true);
    expect(saidOf(err, "fallback text")).toBe(UPDATED);

    const otherFailure = new Failure("runtime", "offline");
    expect(isUpdated(otherFailure)).toBe(false);
    expect(isUpdated(new Error("plain"))).toBe(false);
    expect(isUpdated(null)).toBe(false);
    expect(isUpdated("updated")).toBe(false);
    expect(saidOf(new Error("plain"), "fallback text")).toBe("fallback text");
  });
});

describe("ofThisBuild & answeredGone", () => {
  it("accepts only same-origin _astro URLs and rejects malformed or foreign addresses", () => {
    expect(ofThisBuild(BUILD_URL, HERE)).toBe(true);
    expect(ofThisBuild(new URL(BUILD_URL), HERE)).toBe(true);

    // Cross-origin, non-_astro, missing origin, or malformed URL
    expect(ofThisBuild("https://other.test/_astro/worker.js", HERE)).toBe(false);
    expect(ofThisBuild(`${ORIGIN}/models/qwen.bin`, HERE)).toBe(false);
    expect(ofThisBuild(BUILD_URL, undefined)).toBe(false);
    expect(ofThisBuild(BUILD_URL, {})).toBe(false);
    expect(ofThisBuild("", HERE)).toBe(false);
    expect(ofThisBuild("not-a-valid-url", HERE)).toBe(false);
  });

  it("returns true from answeredGone exclusively on 404 for a build URL", () => {
    expect(answeredGone(BUILD_URL, 404, HERE)).toBe(true);
    expect(answeredGone(BUILD_URL, 200, HERE)).toBe(false);
    expect(answeredGone(BUILD_URL, 500, HERE)).toBe(false);
    expect(answeredGone(BUILD_URL, 410, HERE)).toBe(false);
    expect(answeredGone(BUILD_URL, Number.NaN, HERE)).toBe(false);
    expect(answeredGone(`${ORIGIN}/models/a.bin`, 404, HERE)).toBe(false);
  });
});

describe("gone() HEAD probe, timeout guards, and error fallback", () => {
  it("sends HEAD with cache: 'no-store' and returns true only on 404", async () => {
    const seen: { address: string; init: RequestInit }[] = [];
    const fetch404: Probe["fetch"] = async (address, init) => {
      seen.push({ address, init });
      return { status: 404 };
    };
    expect(await gone(BUILD_URL, { fetch: fetch404, here: HERE })).toBe(true);
    expect(seen).toHaveLength(1);
    expect(seen[0].address).toBe(BUILD_URL);
    expect(seen[0].init.method).toBe("HEAD");
    expect(seen[0].init.cache).toBe("no-store");
    expect(seen[0].init.signal).toBeInstanceOf(AbortSignal);

    const fetch200: Probe["fetch"] = async () => ({ status: 200 });
    expect(await gone(BUILD_URL, { fetch: fetch200, here: HERE })).toBe(false);
  });

  it("skips fetch for non-build URLs and returns false on network failure or timeout abort", async () => {
    const spy = vi.fn(async () => ({ status: 404 }));
    expect(await gone(`${ORIGIN}/models/m.bin`, { fetch: spy, here: HERE })).toBe(false);
    expect(spy).not.toHaveBeenCalled();

    const failingFetch: Probe["fetch"] = async () => {
      throw new Error("offline");
    };
    expect(await gone(BUILD_URL, { fetch: failingFetch, here: HERE })).toBe(false);

    // Timeout abort returns false cleanly
    const hangingFetch: Probe["fetch"] = (_address, init) =>
      new Promise((_resolve, reject) => {
        init.signal?.addEventListener("abort", () => reject(new Error("aborted")));
      });
    expect(await gone(BUILD_URL, { fetch: hangingFetch, here: HERE, seconds: 0.01 })).toBe(false);
  });

  it("falls back safely when seconds is non-positive, NaN, or Infinity", async () => {
    const fetch404: Probe["fetch"] = async (_address, init) => {
      expect(init.signal?.aborted).toBe(false);
      return { status: 404 };
    };
    expect(await gone(BUILD_URL, { fetch: fetch404, here: HERE, seconds: 0 })).toBe(true);
    expect(await gone(BUILD_URL, { fetch: fetch404, here: HERE, seconds: -5 })).toBe(true);
    expect(await gone(BUILD_URL, { fetch: fetch404, here: HERE, seconds: Number.NaN })).toBe(true);
    expect(await gone(BUILD_URL, { fetch: fetch404, here: HERE, seconds: Number.POSITIVE_INFINITY })).toBe(true);
  });
});

describe("named() & unstarted()", () => {
  it("resolves successful dynamic imports and translates failed imports only when namer is gone", async () => {
    const probeSpy = vi.fn(async () => ({ status: 404 }));
    const value = await named(BUILD_URL, async () => 42, { fetch: probeSpy, here: HERE });
    expect(value).toBe(42);
    expect(probeSpy).not.toHaveBeenCalled();

    // Failed import + namer 404 -> updated(cause)
    const boom = new Error("chunk load error");
    const caught = await named(
      BUILD_URL,
      async () => {
        throw boom;
      },
      { fetch: async () => ({ status: 404 }), here: HERE },
    ).catch((err: unknown) => err);
    expect(isUpdated(caught)).toBe(true);
    expect(caught instanceof Error ? caught.cause : null).toBe(boom);

    // Failed import + namer 200 -> original error preserved
    await expect(
      named(
        BUILD_URL,
        async () => {
          throw boom;
        },
        { fetch: async () => ({ status: 200 }), here: HERE },
      ),
    ).rejects.toBe(boom);

    // Already-updated error does not re-probe gone()
    const already = updated();
    const probeSpy2 = vi.fn(async () => ({ status: 404 }));
    await expect(
      named(
        BUILD_URL,
        async () => {
          throw already;
        },
        { fetch: probeSpy2, here: HERE },
      ),
    ).rejects.toBe(already);
    expect(probeSpy2).not.toHaveBeenCalled();

    // Non-function asking guard
    const callInvalid = (): Promise<unknown> => Reflect.apply(named, undefined, [BUILD_URL, "not-a-fn"]);
    await expect(callInvalid()).rejects.toThrow("asking must be a function");
  });

  it("handles worker unstarted() for empty vs script error events", async () => {
    const goneProbe: Probe = { fetch: async () => ({ status: 404 }), here: HERE };
    const aliveProbe: Probe = { fetch: async () => ({ status: 200 }), here: HERE };

    // Empty message + gone namer -> updated()
    const upd1 = await unstarted(undefined, BUILD_URL, "worker failed", goneProbe);
    expect(isUpdated(upd1)).toBe(true);
    const upd2 = await unstarted({ message: "" }, BUILD_URL, "worker failed", goneProbe);
    expect(isUpdated(upd2)).toBe(true);

    // Non-empty script error message -> skips gone() and returns otherwise
    const probeSpy = vi.fn(async () => ({ status: 404 }));
    const scriptErr = await unstarted({ message: "SyntaxError" }, BUILD_URL, "worker crashed", {
      fetch: probeSpy,
      here: HERE,
    });
    expect(isUpdated(scriptErr)).toBe(false);
    expect(scriptErr.message).toBe("worker crashed");
    expect(probeSpy).not.toHaveBeenCalled();

    // Empty message + alive namer -> otherwise
    const aliveErr = await unstarted(null, BUILD_URL, "worker failed", aliveProbe);
    expect(isUpdated(aliveErr)).toBe(false);
    expect(aliveErr.message).toBe("worker failed");
  });
});
