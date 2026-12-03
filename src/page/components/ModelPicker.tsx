// src/page/components/ModelPicker.tsx (T800.2-T800.4): Command Palette model picker with
// shortcut shelves (OPFS saved, pinned/recent, recommended), toggleable facet filters with
// live match counts, WAI-ARIA dialog & focus trap, full keyboard navigation, collapsible
// family cards, and spec preview.
import { render } from "preact";
import { useEffect, useMemo, useRef, useState } from "preact/hooks";
import { DEFAULT_MODEL } from "../../models.ts";
import {
  PICKER_MODELS,
  type PickerModelMeta,
  type PickerSort,
  type PickerTag,
  type SizeBand,
  assessCompatibility,
  filterAndSortModels,
  formatBytes,
  groupByFamily,
} from "../../models/picker-meta.ts";
import { OTHER } from "../choosing.ts";
import { keepsHere } from "../list.ts";
import {
  browserStorage,
  detectDeviceEnv,
  loadPinnedModels,
  loadRecentModels,
  recordRecentModel,
  togglePinnedModel,
} from "../picker-state.ts";
import { activeModelId, activeModelName, isGenerating, keptModelIds } from "../store.ts";

const ALL_TAG_LABELS: readonly { readonly tag: PickerTag; readonly label: string }[] = [
  { tag: "japanese", label: "Japanese" },
  { tag: "thinking", label: "Thinking" },
  { tag: "vision", label: "Vision" },
  { tag: "translation", label: "Translation" },
  { tag: "judge", label: "Judge" },
  { tag: "site", label: "Built-in" },
];

const TAG_LABELS = ALL_TAG_LABELS.filter(({ tag }) => PICKER_MODELS.some((m) => m.tags.includes(tag)));

const SIZE_LABELS: readonly { readonly band: SizeBand; readonly label: string }[] = [
  { band: "tiny", label: "< 100 MB" },
  { band: "small", label: "100-500 MB" },
  { band: "medium", label: "0.5-2 GB" },
  { band: "large", label: "2 GB+" },
];

const META_BY_ID = new Map<string, PickerModelMeta>(PICKER_MODELS.map((m) => [m.id, m]));
const RECOMMENDED_MODELS = PICKER_MODELS.filter((m) => m.recommended !== undefined);
const IS_MAC = typeof navigator === "object" && /Mac|iPhone|iPad/.test(navigator.platform ?? "");
const SHORTCUT_LABEL = IS_MAC ? "⌘K" : "Ctrl K";

const FOCUSABLE_SELECTOR =
  'button:not([disabled]), input:not([disabled]), select:not([disabled]), a[href], [tabindex]:not([tabindex="-1"])';

type ShelfKey = "saved" | "pinned" | "recommended";

interface ShelfSelection {
  readonly shelf: ShelfKey;
  readonly id: string;
}

function parseSort(value: string): PickerSort {
  if (value === "size-asc" || value === "size-desc" || value === "name") return value;
  return "recommended";
}

function currentLabelFor(selectEl: HTMLSelectElement, currentId: string): string {
  const known = META_BY_ID.get(currentId);
  if (known) return known.name;
  const selected = selectEl.selectedOptions[0];
  if (selected?.textContent) return selected.textContent.split(" — ")[0] ?? selected.textContent;
  return DEFAULT_MODEL.name;
}

function optionIdFor(modelId: string): string {
  return `picker-opt-${modelId.replace(/[^a-zA-Z0-9_-]/g, "_")}`;
}

export function ModelPicker({ selectEl }: { readonly selectEl: HTMLSelectElement }) {
  const storage = useMemo(() => browserStorage(), []);
  const [open, setOpen] = useState(false);
  const [selectedId, setSelectedId] = useState(() => selectEl.value || activeModelId.value || DEFAULT_MODEL.id);
  const [focusedId, setFocusedId] = useState(() => selectEl.value || activeModelId.value || DEFAULT_MODEL.id);
  const [query, setQuery] = useState("");
  const [tags, setTags] = useState<readonly PickerTag[]>([]);
  const [sizeBands, setSizeBands] = useState<readonly SizeBand[]>([]);
  const [worksOnly, setWorksOnly] = useState(true);
  const [keptOnly, setKeptOnly] = useState(false);
  const [sort, setSort] = useState<PickerSort>("recommended");
  const [familyOverrides, setFamilyOverrides] = useState<ReadonlyMap<string, boolean>>(() => new Map());
  const [recentIds, setRecentIds] = useState<readonly string[]>(() => loadRecentModels(storage));
  const [pinnedIds, setPinnedIds] = useState<readonly string[]>(() => loadPinnedModels(storage));
  const [previewScrolled, setPreviewScrolled] = useState(false);
  const [selectedShelf, setSelectedShelf] = useState<ShelfSelection | null>(null);
  const triggerRef = useRef<HTMLButtonElement>(null);
  const modalRef = useRef<HTMLDivElement>(null);
  const searchRef = useRef<HTMLInputElement>(null);
  const listRef = useRef<HTMLDivElement>(null);
  const previewRef = useRef<HTMLElement>(null);
  const previousFocusRef = useRef<HTMLElement | null>(null);

  const keptIds = keptModelIds.value;
  const disabled = isGenerating.value || selectEl.disabled;
  const signalActiveId = activeModelId.value;
  const effectiveSelectedId = signalActiveId || selectedId;

  const defaultShelfFor = (id: string): ShelfSelection | null => {
    if (!META_BY_ID.has(id)) return null;
    if (keptIds.has(id)) return { shelf: "saved", id };
    if (pinnedIds.includes(id) || recentIds.includes(id)) return { shelf: "pinned", id };
    if (RECOMMENDED_MODELS.some((m) => m.id === id)) return { shelf: "recommended", id };
    return null;
  };

  const openModal = () => {
    if (disabled) return;
    previousFocusRef.current = document.activeElement instanceof HTMLElement ? document.activeElement : triggerRef.current;
    setQuery("");
    setTags([]);
    setSizeBands([]);
    setKeptOnly(false);
    setFocusedId(effectiveSelectedId);
    setSelectedShelf(defaultShelfFor(effectiveSelectedId));
    setFamilyOverrides(new Map());
    setOpen(true);
  };

  const closeModal = (restoreFocus = true) => {
    setOpen(false);
    if (restoreFocus) {
      const target = previousFocusRef.current && document.contains(previousFocusRef.current)
        ? previousFocusRef.current
        : triggerRef.current;
      requestAnimationFrame(() => target?.focus());
    }
  };

  useEffect(() => {
    if (keptOnly && keptIds.size === 0) setKeptOnly(false);
  }, [keptOnly, keptIds.size]);

  useEffect(() => {
    setPreviewScrolled(false);
    previewRef.current?.scrollTo({ top: 0 });
  }, [focusedId, open]);

  useEffect(() => {
    const syncFromSelect = () => {
      if (selectEl.value && selectEl.value !== OTHER) {
        setSelectedId(selectEl.value);
        setFocusedId(selectEl.value);
      }
    };
    selectEl.addEventListener("change", syncFromSelect);
    return () => selectEl.removeEventListener("change", syncFromSelect);
  }, [selectEl]);

  useEffect(() => {
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.isComposing) return;
      if ((event.metaKey || event.ctrlKey) && event.key.toLowerCase() === "k") {
        event.preventDefault();
        if (open) closeModal(true);
        else openModal();
      } else if (event.key === "Escape" && open) {
        if (event.target instanceof HTMLSelectElement) return;
        event.preventDefault();
        if (event.target === searchRef.current && query.length > 0) {
          setQuery("");
          listRef.current?.scrollTo({ top: 0 });
          return;
        }
        closeModal(true);
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [open, disabled, query, effectiveSelectedId, keptIds, pinnedIds, recentIds]);

  useEffect(() => {
    if (!open) return;
    const isFinePointer = typeof matchMedia === "function" ? matchMedia("(pointer: fine)").matches : true;
    if (isFinePointer) {
      requestAnimationFrame(() => searchRef.current?.focus());
    } else {
      requestAnimationFrame(() => modalRef.current?.focus());
    }
  }, [open]);

  const env = useMemo(() => detectDeviceEnv(keepsHere), [open]);

  const filtered = useMemo(
    () =>
      filterAndSortModels(
        PICKER_MODELS,
        { query, tags, sizeBands, worksOnly, keptOnly, keptIds, sort },
        env,
      ),
    [query, tags, sizeBands, worksOnly, keptOnly, keptIds, sort, env],
  );

  const allDevicesCount = useMemo(
    () =>
      !open
        ? 0
        : worksOnly
          ? filterAndSortModels(
              PICKER_MODELS,
              { query, tags, sizeBands, worksOnly: false, keptOnly, keptIds },
              env,
            ).length
          : filtered.length,
    [open, query, tags, sizeBands, worksOnly, keptOnly, keptIds, env, filtered.length],
  );

  const tagCounts = useMemo(() => {
    const counts = new Map<PickerTag, number>();
    if (!open) return counts;
    for (const { tag } of TAG_LABELS) {
      const nextTags = tags.includes(tag) ? tags : [...tags, tag];
      counts.set(
        tag,
        filterAndSortModels(PICKER_MODELS, { query, tags: nextTags, sizeBands, worksOnly, keptOnly, keptIds }, env)
          .length,
      );
    }
    return counts;
  }, [open, query, tags, sizeBands, worksOnly, keptOnly, keptIds, env]);

  const sizeCounts = useMemo(() => {
    const counts = new Map<SizeBand, number>();
    if (!open) return counts;
    const base = filterAndSortModels(PICKER_MODELS, { query, tags, sizeBands: [], worksOnly, keptOnly, keptIds }, env);
    for (const { band } of SIZE_LABELS) {
      counts.set(band, base.filter((m) => m.sizeBand === band).length);
    }
    return counts;
  }, [open, query, tags, worksOnly, keptOnly, keptIds, env]);

  const families = useMemo(() => groupByFamily(filtered, sort), [filtered, sort]);
  const visibleOrder = useMemo(() => families.flatMap((f) => f.models), [families]);
  const keptShelf = useMemo(
    () => PICKER_MODELS.filter((m) => keptIds.has(m.id)),
    [keptIds],
  );
  const pinnedAndRecent = useMemo(() => {
    const seen = new Set<string>();
    const list: PickerModelMeta[] = [];
    for (const id of [...pinnedIds, ...recentIds]) {
      if (seen.has(id)) continue;
      const item = META_BY_ID.get(id);
      if (item) {
        seen.add(id);
        list.push(item);
      }
    }
    return list;
  }, [pinnedIds, recentIds]);

  const previewMeta =
    visibleOrder.length === 0
      ? undefined
      : (visibleOrder.some((m) => m.id === focusedId) ? META_BY_ID.get(focusedId) : undefined) ?? visibleOrder[0];
  const previewCompat = previewMeta ? assessCompatibility(previewMeta.entry, env) : undefined;
  const previewFamily = previewMeta ? families.find((f) => f.familyId === previewMeta.familyId) : undefined;
  const activeOptionId =
    previewMeta && previewFamily && familyOverrides.get(previewFamily.familyId) !== false
      ? optionIdFor(previewMeta.id)
      : undefined;

  const chooseModel = (id: string) => {
    if (selectEl.disabled) return;
    selectEl.value = id;
    selectEl.dispatchEvent(new Event("change", { bubbles: true }));
    if (selectEl.value !== id) return;
    setSelectedId(id);
    setRecentIds(recordRecentModel(id, storage));
    closeModal(true);
  };

  const openOtherRepository = () => {
    if (selectEl.disabled) return;
    closeModal(false);
    selectEl.value = OTHER;
    selectEl.dispatchEvent(new Event("change", { bubbles: true }));
  };

  const restoreDefaultView = () => {
    setFamilyOverrides(new Map());
    setFocusedId(effectiveSelectedId);
    setSelectedShelf(defaultShelfFor(effectiveSelectedId));
    listRef.current?.scrollTo({ top: 0 });
  };

  const resetFilters = () => {
    setQuery("");
    setTags([]);
    setSizeBands([]);
    setKeptOnly(false);
    setWorksOnly(true);
    setSort("recommended");
    restoreDefaultView();
    const isFinePointer = typeof matchMedia === "function" ? matchMedia("(pointer: fine)").matches : true;
    requestAnimationFrame(() => (isFinePointer ? searchRef.current : modalRef.current)?.focus());
  };

  const toggleTag = (tag: PickerTag) => {
    const next = tags.includes(tag) ? tags.filter((item) => item !== tag) : [...tags, tag];
    setTags(next);
    if (next.length === 0 && sizeBands.length === 0 && !keptOnly && !query.trim()) {
      restoreDefaultView();
    } else {
      listRef.current?.scrollTo({ top: 0 });
    }
  };

  const toggleSize = (band: SizeBand) => {
    const next = sizeBands.includes(band) ? sizeBands.filter((item) => item !== band) : [...sizeBands, band];
    setSizeBands(next);
    if (next.length === 0 && tags.length === 0 && !keptOnly && !query.trim()) {
      restoreDefaultView();
    } else {
      listRef.current?.scrollTo({ top: 0 });
    }
  };

  const isSearching = query.trim().length > 0 || tags.length > 0 || sizeBands.length > 0 || keptOnly;
  const hasActiveFilters = isSearching || !worksOnly || sort !== "recommended";

  const isFamilyExpanded = (family: (typeof families)[number]) => {
    const override = familyOverrides.get(family.familyId);
    if (override !== undefined) return override;
    const hasActive = family.models.some((m) => m.id === effectiveSelectedId || m.id === previewMeta?.id);
    return isSearching || family.models.length === 1 || hasActive;
  };

  const toggleFamily = (family: (typeof families)[number]) => {
    const current = isFamilyExpanded(family);
    setFamilyOverrides((prev) => {
      const next = new Map(prev);
      next.set(family.familyId, !current);
      return next;
    });
  };

  const focusModel = (id: string, scrollIntoView = false, shelf?: ShelfKey) => {
    if (shelf && !visibleOrder.some((m) => m.id === id)) {
      setQuery("");
      setTags([]);
      setSizeBands([]);
      setKeptOnly(false);
      const meta = META_BY_ID.get(id);
      if (meta && assessCompatibility(meta.entry, env).level === "exceeds") {
        setWorksOnly(false);
      }
    }
    setFocusedId(id);
    setSelectedShelf(shelf ? { shelf, id } : null);
    const meta = META_BY_ID.get(id);
    if (meta) {
      setFamilyOverrides((prev) => {
        if (prev.get(meta.familyId) === false) {
          const next = new Map(prev);
          next.set(meta.familyId, true);
          return next;
        }
        return prev;
      });
    }
    if (scrollIntoView) {
      requestAnimationFrame(() => {
        const el = listRef.current?.querySelector<HTMLElement>(`#${optionIdFor(id)}`);
        el?.scrollIntoView({ block: "nearest" });
      });
    }
  };

  const handleModalKeyDown = (event: KeyboardEvent) => {
    if (event.isComposing) return;

    if (event.key === "Tab" && modalRef.current) {
      const focusables = [...modalRef.current.querySelectorAll<HTMLElement>(FOCUSABLE_SELECTOR)].filter(
        (el) => el.offsetParent !== null,
      );
      if (focusables.length > 0) {
        const first = focusables[0];
        const last = focusables[focusables.length - 1];
        if (event.shiftKey && (document.activeElement === first || document.activeElement === modalRef.current)) {
          event.preventDefault();
          last.focus();
          return;
        }
        if (!event.shiftKey && document.activeElement === last) {
          event.preventDefault();
          first.focus();
          return;
        }
      }
    }

    if (event.target instanceof HTMLSelectElement) return;

    if (event.key === "ArrowDown" || event.key === "ArrowUp") {
      if (visibleOrder.length === 0) return;
      event.preventDefault();
      const idx = visibleOrder.findIndex((m) => m.id === previewMeta?.id);
      const step = event.key === "ArrowDown" ? 1 : -1;
      const nextIdx = idx < 0 ? 0 : (idx + step + visibleOrder.length) % visibleOrder.length;
      const target = visibleOrder[nextIdx];
      if (target) focusModel(target.id, true);
      return;
    }

    if (
      (event.key === "Home" || event.key === "End") &&
      event.target instanceof HTMLElement &&
      listRef.current?.contains(event.target) &&
      visibleOrder.length > 0
    ) {
      event.preventDefault();
      const target = event.key === "Home" ? visibleOrder[0] : visibleOrder[visibleOrder.length - 1];
      if (target) focusModel(target.id, true);
      return;
    }

    if (event.key === "Enter") {
      const target = event.target instanceof HTMLElement ? event.target : null;
      if (target === searchRef.current && previewMeta) {
        event.preventDefault();
        chooseModel(previewMeta.id);
      } else if (
        target &&
        (target.classList.contains("picker-variant") || target.classList.contains("picker-shelf-chip")) &&
        target.dataset.modelId
      ) {
        event.preventDefault();
        chooseModel(target.dataset.modelId);
      }
    }
  };

  const togglePin = (id: string) => {
    setPinnedIds(togglePinnedModel(id, storage));
  };

  const triggerLabel = (effectiveSelectedId === "local" && activeModelName.value) || currentLabelFor(selectEl, effectiveSelectedId);

  return (
    <>
      <button
        ref={triggerRef}
        type="button"
        id="model-picker-trigger"
        class="picker-trigger"
        disabled={disabled}
        aria-label={`Model: ${triggerLabel}`}
        aria-haspopup="dialog"
        aria-expanded={open}
        aria-controls={open ? "picker-dialog" : undefined}
        onClick={openModal}
      >
        <span class="picker-trigger-name">{triggerLabel}</span>
        <kbd class="picker-trigger-kbd" aria-hidden="true">
          {SHORTCUT_LABEL}
        </kbd>
      </button>

      {open && (
        <div
          class="picker-backdrop"
          onClick={(event) => {
            if (event.target === event.currentTarget) closeModal(true);
          }}
        >
          <div
            ref={modalRef}
            id="picker-dialog"
            class="picker-modal"
            role="dialog"
            aria-modal="true"
            aria-labelledby="picker-title"
            tabIndex={-1}
            onKeyDown={handleModalKeyDown}
          >
            <h2 id="picker-title" class="picker-sr-only">
              Choose a model
            </h2>
            <div class="picker-header">
              <div class="picker-search-wrap">
                <input
                  ref={searchRef}
                  type="search"
                  role="combobox"
                  list={undefined}
                  aria-expanded={families.length > 0 ? "true" : "false"}
                  aria-controls="picker-model-list"
                  aria-activedescendant={activeOptionId}
                  aria-autocomplete="list"
                  class="picker-search"
                  value={query}
                  placeholder={`Search ${PICKER_MODELS.length} models (name, family, 日本語, 翻訳, 思考, 軽量)...`}
                  aria-label="Search models"
                  onInput={(event) => {
                    const next = event.currentTarget.value;
                    setQuery(next);
                    if (!next.trim() && tags.length === 0 && sizeBands.length === 0 && !keptOnly) {
                      restoreDefaultView();
                    } else {
                      listRef.current?.scrollTo({ top: 0 });
                    }
                  }}
                />
                {query.length > 0 && (
                  <button
                    type="button"
                    class="picker-search-clear"
                    aria-label="Clear search"
                    onClick={() => {
                      setQuery("");
                      if (tags.length === 0 && sizeBands.length === 0 && !keptOnly) restoreDefaultView();
                      searchRef.current?.focus();
                    }}
                  >
                    <span aria-hidden="true">×</span>
                  </button>
                )}
              </div>
              <button type="button" class="picker-close" onClick={() => closeModal(true)}>
                Close
              </button>
            </div>

            <div class="picker-shelves" role="radiogroup" aria-label="Quick model selection">
              {keptShelf.length > 0 && (
                <div class="picker-shelf-row" role="group" aria-labelledby="picker-shelf-saved">
                  <span id="picker-shelf-saved" class="picker-shelf-label">
                    Saved (OPFS)
                  </span>
                  {keptShelf.slice(0, 8).map((item) => {
                    const isShelfSelected =
                      selectedShelf?.shelf === "saved" && selectedShelf.id === item.id && previewMeta?.id === item.id;
                    return (
                      <button
                        key={item.id}
                        type="button"
                        role="radio"
                        aria-checked={isShelfSelected ? "true" : "false"}
                        class="picker-shelf-chip"
                        data-model-id={item.id}
                        data-selected={String(isShelfSelected)}
                        title="Click to preview · Double-click or Enter to load"
                        onClick={() => focusModel(item.id, true, "saved")}
                        onDblClick={() => chooseModel(item.id)}
                      >
                        {item.name}
                      </button>
                    );
                  })}
                </div>
              )}

              {pinnedAndRecent.length > 0 && (
                <div class="picker-shelf-row" role="group" aria-labelledby="picker-shelf-pinned">
                  <span id="picker-shelf-pinned" class="picker-shelf-label">
                    Pinned / Recent
                  </span>
                  {pinnedAndRecent.slice(0, 8).map((item) => {
                    const isShelfSelected =
                      selectedShelf?.shelf === "pinned" && selectedShelf.id === item.id && previewMeta?.id === item.id;
                    return (
                      <button
                        key={item.id}
                        type="button"
                        role="radio"
                        aria-checked={isShelfSelected ? "true" : "false"}
                        class="picker-shelf-chip"
                        data-model-id={item.id}
                        data-selected={String(isShelfSelected)}
                        title="Click to preview · Double-click or Enter to load"
                        onClick={() => focusModel(item.id, true, "pinned")}
                        onDblClick={() => chooseModel(item.id)}
                      >
                        {pinnedIds.includes(item.id) && <span aria-hidden="true">★ </span>}
                        {item.name}
                      </button>
                    );
                  })}
                </div>
              )}

              <div class="picker-shelf-row" role="group" aria-labelledby="picker-shelf-rec">
                <span id="picker-shelf-rec" class="picker-shelf-label">
                  Recommended
                </span>
                {RECOMMENDED_MODELS.map((item) => {
                  const isShelfSelected =
                    selectedShelf?.shelf === "recommended" && selectedShelf.id === item.id && previewMeta?.id === item.id;
                  return (
                    <button
                      key={item.id}
                      type="button"
                      role="radio"
                      aria-checked={isShelfSelected ? "true" : "false"}
                      class="picker-shelf-chip"
                      data-model-id={item.id}
                      data-selected={String(isShelfSelected)}
                      title="Click to preview · Double-click or Enter to load"
                      onClick={() => focusModel(item.id, true, "recommended")}
                      onDblClick={() => chooseModel(item.id)}
                    >
                      {item.name}
                    </button>
                  );
                })}
              </div>
            </div>

            <div class="picker-controls">
              <div class="picker-chips-row">
                {TAG_LABELS.map(({ tag, label }) => {
                  const active = tags.includes(tag);
                  const count = tagCounts.get(tag) ?? 0;
                  return (
                    <button
                      key={tag}
                      type="button"
                      class="picker-chip"
                      aria-pressed={active ? "true" : "false"}
                      data-active={active ? "true" : "false"}
                      data-empty={String(!active && count === 0)}
                      onClick={() => toggleTag(tag)}
                    >
                      {active && <span aria-hidden="true">✓ </span>}
                      {label}
                      <span class="picker-chip-count" aria-hidden="true">
                        {count}
                      </span>
                    </button>
                  );
                })}
                <span class="picker-divider" aria-hidden="true" />
                {SIZE_LABELS.map(({ band, label }) => {
                  const active = sizeBands.includes(band);
                  const count = sizeCounts.get(band) ?? 0;
                  return (
                    <button
                      key={band}
                      type="button"
                      class="picker-chip"
                      aria-pressed={active ? "true" : "false"}
                      data-active={active ? "true" : "false"}
                      data-empty={String(!active && count === 0)}
                      onClick={() => toggleSize(band)}
                    >
                      {active && <span aria-hidden="true">✓ </span>}
                      {label}
                      <span class="picker-chip-count" aria-hidden="true">
                        {count}
                      </span>
                    </button>
                  );
                })}
                {keptIds.size > 0 && (
                  <button
                    type="button"
                    class="picker-chip"
                    aria-pressed={keptOnly ? "true" : "false"}
                    data-active={keptOnly ? "true" : "false"}
                    onClick={() =>
                      setKeptOnly((prev) => {
                        const next = !prev;
                        if (!next && tags.length === 0 && sizeBands.length === 0 && !query.trim()) {
                          restoreDefaultView();
                        } else {
                          listRef.current?.scrollTo({ top: 0 });
                        }
                        return next;
                      })
                    }
                  >
                    {keptOnly && <span aria-hidden="true">✓ </span>}
                    Saved only
                    <span class="picker-chip-count" aria-hidden="true">
                      {keptIds.size}
                    </span>
                  </button>
                )}
              </div>

              <div class="picker-meta-controls">
                {hasActiveFilters && (
                  <button type="button" class="picker-clear-btn" onClick={resetFilters}>
                    Clear
                  </button>
                )}
                <label class="picker-toggle">
                  <input
                    type="checkbox"
                    checked={worksOnly}
                    onChange={(event) => setWorksOnly(event.currentTarget.checked)}
                  />
                  Works on this device
                </label>
                <select
                  class="picker-sort"
                  aria-label="Sort models"
                  value={sort}
                  onChange={(event) => setSort(parseSort(event.currentTarget.value))}
                >
                  <option value="recommended">Recommended</option>
                  <option value="size-asc">Smallest first</option>
                  <option value="size-desc">Largest first</option>
                  <option value="name">Name (A-Z)</option>
                </select>
              </div>
            </div>

            <div class="picker-body">
              <div ref={listRef} id="picker-model-list" class="picker-list" role="listbox" aria-label="Model families">
                {families.length === 0 ? (
                  <div class="picker-empty" role="status" aria-live="polite">
                    <p class="picker-preview-note">
                      {worksOnly && allDevicesCount > 0
                        ? `No models fit this device under the current filters (${allDevicesCount} available on larger devices).`
                        : "No models match your filters."}
                    </p>
                    <div class="picker-empty-actions">
                      {worksOnly && allDevicesCount > 0 && (
                        <button type="button" class="picker-pin-btn" onClick={() => { setWorksOnly(false); requestAnimationFrame(() => (searchRef.current ?? modalRef.current)?.focus()); }}>
                          Show all devices ({allDevicesCount})
                        </button>
                      )}
                      {hasActiveFilters && (
                        <button type="button" class="picker-pin-btn" onClick={resetFilters}>
                          Reset filters
                        </button>
                      )}
                    </div>
                  </div>
                ) : (
                  families.map((family) => {
                    const isExpanded = isFamilyExpanded(family);
                    const variantsId = `picker-fam-${family.familyId.replace(/[^a-zA-Z0-9_-]/g, "_")}`;
                    const rangeText =
                      family.minDownloadBytes === family.maxDownloadBytes
                        ? formatBytes(family.minDownloadBytes)
                        : `${formatBytes(family.minDownloadBytes)} - ${formatBytes(family.maxDownloadBytes)}`;

                    return (
                      <section key={family.familyId} class="picker-family">
                        <button
                          type="button"
                          class="picker-family-header"
                          aria-expanded={isExpanded}
                          aria-controls={variantsId}
                          onClick={() => toggleFamily(family)}
                        >
                          <span class="picker-family-title">
                            <span aria-hidden="true">{isExpanded ? "▾ " : "▸ "}</span>
                            {family.familyLabel}
                          </span>
                          <span class="picker-family-meta">
                            {family.models.length} {family.models.length === 1 ? "variant" : "variants"} · {rangeText}
                          </span>
                        </button>
                        {isExpanded && (
                          <div id={variantsId} class="picker-variants">
                            {family.models.map((item) => {
                              const compat = assessCompatibility(item.entry, env);
                              const isKept = keptIds.has(item.id);
                              const isCurrent = item.id === effectiveSelectedId;
                              const isPinned = pinnedIds.includes(item.id);
                              return (
                                <button
                                  key={item.id}
                                  id={optionIdFor(item.id)}
                                  type="button"
                                  role="option"
                                  aria-selected={item.id === previewMeta?.id ? "true" : "false"}
                                  class="picker-variant"
                                  aria-current={isCurrent ? "true" : undefined}
                                  data-model-id={item.id}
                                  data-focused={String(item.id === previewMeta?.id)}
                                  data-selected={String(isCurrent)}
                                  title="Click to preview · Double-click or Enter to load"
                                  onClick={() => focusModel(item.id)}
                                  onDblClick={() => chooseModel(item.id)}
                                >
                                  <span class="picker-variant-label">
                                    {isPinned && <span aria-hidden="true">★ </span>}
                                    {item.variantLabel}
                                  </span>
                                  <span class="picker-variant-badges">
                                    {isCurrent && <span class="picker-badge picker-badge-current">Current</span>}
                                    {isKept && <span class="picker-badge">OPFS</span>}
                                    <span class="picker-badge" data-level={compat.level}>
                                      {compat.label}
                                    </span>
                                    <span class="picker-family-meta">{formatBytes(item.downloadBytes)}</span>
                                  </span>
                                </button>
                              );
                            })}
                          </div>
                        )}
                      </section>
                    );
                  })
                )}
              </div>

              <aside ref={previewRef} class="picker-preview" aria-label="Model details" onScroll={(event) => setPreviewScrolled(event.currentTarget.scrollTop > 4)}>
                {previewMeta && previewCompat ? (
                  <>
                    <div class="picker-preview-sticky" data-scrolled={String(previewScrolled)}>
                      <h3 class="picker-preview-title">{previewMeta.name}</h3>
                      <div class="picker-preview-actions">
                        <button
                          type="button"
                          class="picker-load-btn"
                          onClick={() => chooseModel(previewMeta.id)}
                        >
                          {previewMeta.id === effectiveSelectedId ? "Reload model" : "Load model"}
                        </button>
                        <button
                          type="button"
                          class="picker-pin-btn"
                          aria-pressed={pinnedIds.includes(previewMeta.id) ? "true" : "false"}
                          onClick={() => togglePin(previewMeta.id)}
                        >
                          {pinnedIds.includes(previewMeta.id) ? "Unpin" : "Pin"}
                        </button>
                      </div>
                    </div>
                    <p class="picker-preview-note">{previewMeta.note}</p>
                    <div class="picker-preview-tags">
                      <span class="picker-badge" data-level={previewCompat.level}>
                        {previewCompat.label}
                      </span>
                      {keptIds.has(previewMeta.id) && <span class="picker-badge">Saved in OPFS</span>}
                      {previewMeta.tags.map((tag) => (
                        <span key={tag} class="picker-badge">
                          {tag}
                        </span>
                      ))}
                    </div>
                    <dl class="picker-specs">
                      <dt>Download</dt>
                      <dd>{formatBytes(previewMeta.downloadBytes)}</dd>
                      <dt>Est. memory</dt>
                      <dd>{formatBytes(previewCompat.estimatedMemoryBytes)}</dd>
                      <dt>Backend</dt>
                      <dd>{previewCompat.backendHint}</dd>
                      <dt>Storage</dt>
                      <dd>
                        {keptIds.has(previewMeta.id)
                          ? "Saved in this browser (instant load)"
                          : previewMeta.asksBefore
                            ? "Downloads on confirmation (> 500 MB)"
                            : "Downloads on first load"}
                      </dd>
                      {previewMeta.license && (
                        <>
                          <dt>License</dt>
                          <dd>{previewMeta.license}</dd>
                        </>
                      )}
                      {previewMeta.sourceRepo && (
                        <>
                          <dt>Source</dt>
                          <dd class="picker-mono">{previewMeta.sourceRepo}</dd>
                        </>
                      )}
                    </dl>
                    <p class="picker-preview-note">{previewCompat.reason}</p>
                  </>
                ) : (
                  <p class="picker-preview-note">No model selected.</p>
                )}
              </aside>
            </div>

            <div class="picker-footer">
              <span role="status" aria-live="polite" aria-atomic="true">
                Showing {filtered.length} of {PICKER_MODELS.length} models in {families.length}{" "}
                {families.length === 1 ? "family" : "families"}
                <span class="picker-kbd-hint"> · ↑↓ navigate · Enter load · Esc close</span>
              </span>
              <button type="button" class="picker-other-btn" onClick={openOtherRepository}>
                Other Hugging Face repository...
              </button>
            </div>
          </div>
        </div>
      )}
    </>
  );
}

export function mountModelPicker(selectEl: HTMLSelectElement | null) {
  if (!selectEl || !selectEl.parentElement) return;
  selectEl.classList.add("picker-native-select");
  selectEl.tabIndex = -1;
  selectEl.setAttribute("aria-hidden", "true");
  const host = document.createElement("span");
  host.id = "model-picker-host";
  selectEl.insertAdjacentElement("afterend", host);
  render(<ModelPicker selectEl={selectEl} />, host);
}
