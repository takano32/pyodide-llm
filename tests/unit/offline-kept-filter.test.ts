// tests/unit/offline-kept-filter.test.ts (T1311):
// Offline mode cached-only model filter auto-toggle, manual override preservation, and online restore.
import { describe, expect, it } from "vitest";
import { PICKER_MODELS, filterAndSortModels } from "../../src/models/picker-meta.ts";
import { resolveOfflineKeptOnlyFilter } from "../../src/page/offline.ts";

describe("T1311 offline cached-only model filter toggle", () => {
  it("auto-enables keptOnly when entering offline with cached models, respects manual override, and restores online", () => {
    // Online initial state
    let state = { keptOnly: false, autoEnabledByOffline: false };

    // Transition to offline with 2 cached models -> auto-enabled
    state = resolveOfflineKeptOnlyFilter(state, { offline: true, keptCount: 2 });
    expect(state).toEqual({ keptOnly: true, autoEnabledByOffline: true });

    // User manually toggles keptOnly OFF while staying offline -> stays OFF (does not snap back)
    const manualOff = resolveOfflineKeptOnlyFilter(
      { keptOnly: false, autoEnabledByOffline: true },
      { offline: true, keptCount: 2 },
    );
    expect(manualOff.keptOnly).toBe(false);

    // Transition back online from auto-enabled state -> restores to false
    const backOnline = resolveOfflineKeptOnlyFilter(state, { offline: false, keptCount: 2 });
    expect(backOnline).toEqual({ keptOnly: false, autoEnabledByOffline: false });

    // Manually enabled online -> stays enabled online
    const manualOnline = resolveOfflineKeptOnlyFilter(
      { keptOnly: true, autoEnabledByOffline: false },
      { offline: false, keptCount: 2 },
    );
    expect(manualOnline).toEqual({ keptOnly: true, autoEnabledByOffline: false });

    // When cached count drops to 0 -> always disables keptOnly
    const empty = resolveOfflineKeptOnlyFilter(state, { offline: true, keptCount: 0 });
    expect(empty).toEqual({ keptOnly: false, autoEnabledByOffline: false });
  });

  it("filters PICKER_MODELS strictly to cached model IDs when keptOnly is active", () => {
    const first = PICKER_MODELS[0];
    expect(first).toBeDefined();
    if (!first) return;
    const keptIds = new Set<string>([first.id]);
    const filtered = filterAndSortModels(
      PICKER_MODELS,
      {
        query: "",
        tags: [],
        sizeBands: [],
        maker: "",
        worksOnly: false,
        keptOnly: true,
        keptIds,
        sort: "recommended",
      },
      { gpu: true, ramGiB: 16 },
    );
    expect(filtered.length).toBe(1);
    expect(filtered[0]?.id).toBe(first.id);
  });
});
