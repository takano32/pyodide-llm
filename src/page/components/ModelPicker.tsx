// src/page/components/ModelPicker.tsx (T800.2-T800.4, T890.2.1): Command Palette model picker
// orchestrating keyboard/dialog state across ModelPickerFilters, ModelCard, and ModelDetails.
import "../../styles/picker.css";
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
  groupByFamily,
} from "../../models/picker-meta.ts";
import { OTHER } from "../choosing.ts";
import { getLocale, onLocaleChange, t } from "../i18n.ts";
import { deleteKeptModel, keepsHere } from "../list.ts";
import {
  browserStorage,
  detectDeviceEnv,
  loadFavoriteModels,
  loadRecentModels,
  recordRecentModel,
  sortWithPinnedModels,
  toggleFavoriteModel,
} from "../picker-state.ts";
import { OFFLINE_KEPT_FILTER_EVENT, resolveOfflineKeptOnlyFilter } from "../offline.ts";
import { activeModelId, activeModelName, isGenerating, isOffline, keptModelIds } from "../store.ts";
import { ModelFamilyList, optionIdFor } from "./ModelCard.tsx";
import { ModelDetails } from "./ModelDetails.tsx";
import {
  ModelPickerFilters,
  ModelPickerShelves,
  SIZE_LABELS,
  TAG_LABELS,
  type ShelfKey,
  type ShelfSelection,
} from "./ModelPickerFilters.tsx";

const META_BY_ID = new Map<string, PickerModelMeta>(PICKER_MODELS.map((m) => [m.id, m]));
const RECOMMENDED_MODELS = PICKER_MODELS.filter((m) => m.recommended !== undefined);
const IS_MAC = typeof navigator === "object" && /Mac|iPhone|iPad/.test(navigator.platform ?? "");
const SHORTCUT_LABEL = IS_MAC ? "⌘K" : "Ctrl K";
const FOCUSABLE_SELECTOR =
  'button:not([disabled]), input:not([disabled]), select:not([disabled]), a[href], [tabindex]:not([tabindex="-1"])';

function currentLabelFor(selectEl: HTMLSelectElement, currentId: string): string {
  const known = META_BY_ID.get(currentId);
  if (known) return known.name;
  const selected = selectEl.selectedOptions[0];
  if (selected?.textContent) return selected.textContent.split(" — ")[0] ?? selected.textContent;
  return DEFAULT_MODEL.name;
}

function hasFinePointer(): boolean {
  return typeof matchMedia === "function" ? matchMedia("(pointer: fine)").matches : true;
}

export function ModelPicker({ selectEl }: { readonly selectEl: HTMLSelectElement }) {
  const storage = useMemo(() => browserStorage(), []);
  const [open, setOpen] = useState(false);
  const [locale, setLocaleState] = useState(getLocale);
  const [selectedId, setSelectedId] = useState(() => selectEl.value || activeModelId.value || DEFAULT_MODEL.id);
  const [focusedId, setFocusedId] = useState(() => selectEl.value || activeModelId.value || DEFAULT_MODEL.id);
  const [query, setQuery] = useState("");
  const [tags, setTags] = useState<readonly PickerTag[]>([]);
  const [sizeBands, setSizeBands] = useState<readonly SizeBand[]>([]);
  const [maker, setMaker] = useState("");
  const [worksOnly, setWorksOnly] = useState(true);
  const [keptOnly, setKeptOnly] = useState(false);
  const [sort, setSort] = useState<PickerSort>("recommended");
  const [familyOverrides, setFamilyOverrides] = useState<ReadonlyMap<string, boolean>>(() => new Map());
  const [recentIds, setRecentIds] = useState<readonly string[]>(() => loadRecentModels(storage));
  const [pinnedIds, setPinnedIds] = useState<readonly string[]>(() => loadFavoriteModels(storage));
  const [previewScrolled, setPreviewScrolled] = useState(false);
  const [deletingId, setDeletingId] = useState<string | null>(null);
  const [selectedShelf, setSelectedShelf] = useState<ShelfSelection | null>(null);
  const triggerRef = useRef<HTMLButtonElement>(null);
  const modalRef = useRef<HTMLDivElement>(null);
  const searchRef = useRef<HTMLInputElement>(null);
  const listRef = useRef<HTMLDivElement>(null);
  const previewRef = useRef<HTMLElement>(null);
  const previousFocusRef = useRef<HTMLElement | null>(null);

  const keptIds = keptModelIds.value;
  const offline = isOffline.value;
  const disabled = isGenerating.value || selectEl.disabled;
  const effectiveSelectedId = activeModelId.value || selectedId;

  const defaultShelfFor = (id: string): ShelfSelection | null => {
    if (!META_BY_ID.has(id)) return null;
    if (keptIds.has(id)) return { shelf: "saved", id };
    if (pinnedIds.includes(id) || recentIds.includes(id)) return { shelf: "pinned", id };
    if (RECOMMENDED_MODELS.some((m) => m.id === id)) return { shelf: "recommended", id };
    return null;
  };

  const clearTransientFilters = () => {
    setQuery("");
    setTags([]);
    setSizeBands([]);
    setMaker("");
    setKeptOnly(offline && keptIds.size > 0);
  };

  const openModal = () => {
    if (disabled) return;
    previousFocusRef.current = document.activeElement instanceof HTMLElement ? document.activeElement : triggerRef.current;
    clearTransientFilters();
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

  useEffect(() => onLocaleChange(setLocaleState), []);

  const autoEnabledByOfflineRef = useRef(false);

  useEffect(() => {
    setKeptOnly((prevKeptOnly) => {
      const next = resolveOfflineKeptOnlyFilter(
        { keptOnly: prevKeptOnly, autoEnabledByOffline: autoEnabledByOfflineRef.current },
        { offline, keptCount: keptIds.size },
      );
      autoEnabledByOfflineRef.current = next.autoEnabledByOffline;
      return next.keptOnly;
    });
  }, [offline, keptIds.size]);

  useEffect(() => {
    const onOfflineFilter = () => {
      if (keptModelIds.value.size > 0) {
        autoEnabledByOfflineRef.current = true;
        setKeptOnly(true);
      }
    };
    window.addEventListener(OFFLINE_KEPT_FILTER_EVENT, onOfflineFilter);
    return () => window.removeEventListener(OFFLINE_KEPT_FILTER_EVENT, onOfflineFilter);
  }, []);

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
          syncViewAfterFilter("", tags, sizeBands, maker, keptOnly);
          return;
        }
        closeModal(true);
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [open, disabled, query, tags, sizeBands, maker, keptOnly, effectiveSelectedId, keptIds, pinnedIds, recentIds]);

  useEffect(() => {
    if (!open) return;
    requestAnimationFrame(() => (hasFinePointer() ? searchRef.current : modalRef.current)?.focus());
  }, [open]);

  const env = useMemo(() => detectDeviceEnv(keepsHere), [open]);

  const filtered = useMemo(
    () => filterAndSortModels(PICKER_MODELS, { query, tags, sizeBands, maker, worksOnly, keptOnly, keptIds, sort }, env),
    [query, tags, sizeBands, maker, worksOnly, keptOnly, keptIds, sort, env],
  );

  const allDevicesCount = useMemo(
    () =>
      !open
        ? 0
        : worksOnly
          ? filterAndSortModels(PICKER_MODELS, { query, tags, sizeBands, maker, worksOnly: false, keptOnly, keptIds }, env).length
          : filtered.length,
    [open, query, tags, sizeBands, maker, worksOnly, keptOnly, keptIds, env, filtered.length],
  );

  const tagCounts = useMemo(() => {
    const counts = new Map<PickerTag, number>();
    if (!open) return counts;
    for (const { tag } of TAG_LABELS) {
      const nextTags = tags.includes(tag) ? tags : [...tags, tag];
      counts.set(tag, filterAndSortModels(PICKER_MODELS, { query, tags: nextTags, sizeBands, maker, worksOnly, keptOnly, keptIds }, env).length);
    }
    return counts;
  }, [open, query, tags, sizeBands, maker, worksOnly, keptOnly, keptIds, env]);

  const sizeCounts = useMemo(() => {
    const counts = new Map<SizeBand, number>();
    if (!open) return counts;
    const base = filterAndSortModels(PICKER_MODELS, { query, tags, sizeBands: [], maker, worksOnly, keptOnly, keptIds }, env);
    for (const { band } of SIZE_LABELS) counts.set(band, base.filter((m) => m.sizeBand === band).length);
    return counts;
  }, [open, query, tags, maker, worksOnly, keptOnly, keptIds, env]);

  const makerCounts = useMemo(() => {
    const counts = new Map<string, number>();
    if (!open) return counts;
    const base = filterAndSortModels(PICKER_MODELS, { query, tags, sizeBands, maker: "", worksOnly, keptOnly, keptIds }, env);
    for (const item of base) counts.set(item.makerId, (counts.get(item.makerId) ?? 0) + 1);
    return counts;
  }, [open, query, tags, sizeBands, worksOnly, keptOnly, keptIds, env]);

  const orderedFiltered = useMemo(
    () => sortWithPinnedModels(filtered, pinnedIds, recentIds),
    [filtered, pinnedIds, recentIds],
  );
  const families = useMemo(() => groupByFamily(orderedFiltered, sort), [orderedFiltered, sort]);
  const visibleOrder = useMemo(() => families.flatMap((f) => f.models), [families]);
  const keptShelf = useMemo(() => PICKER_MODELS.filter((m) => keptIds.has(m.id)), [keptIds]);
  const pinnedAndRecent = useMemo(() => {
    const allowed = new Set([...pinnedIds, ...recentIds]);
    return sortWithPinnedModels(
      PICKER_MODELS.filter((m) => allowed.has(m.id)),
      pinnedIds,
      recentIds,
    );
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
    clearTransientFilters();
    setWorksOnly(true);
    setSort("recommended");
    restoreDefaultView();
    requestAnimationFrame(() => (hasFinePointer() ? searchRef.current : modalRef.current)?.focus());
  };

  const syncViewAfterFilter = (
    nextQuery: string,
    nextTags: readonly PickerTag[],
    nextSizeBands: readonly SizeBand[],
    nextMaker: string,
    nextKeptOnly: boolean,
  ) => {
    if (!nextQuery.trim() && nextTags.length === 0 && nextSizeBands.length === 0 && !nextMaker && !nextKeptOnly) {
      restoreDefaultView();
    } else {
      listRef.current?.scrollTo({ top: 0 });
    }
  };

  const isSearching = query.trim().length > 0 || tags.length > 0 || sizeBands.length > 0 || maker.length > 0 || keptOnly;
  const hasActiveFilters = isSearching || !worksOnly || sort !== "recommended";

  const isFamilyExpanded = (family: (typeof families)[number]) => {
    const override = familyOverrides.get(family.familyId);
    if (override !== undefined) return override;
    const hasActive = family.models.some((m) => m.id === effectiveSelectedId || m.id === previewMeta?.id);
    return isSearching || family.models.length === 1 || hasActive;
  };

  const toggleFamily = (family: (typeof families)[number]) => {
    const current = isFamilyExpanded(family);
    setFamilyOverrides((prev) => new Map(prev).set(family.familyId, !current));
  };

  const focusModel = (id: string, scrollIntoView = false, shelf?: ShelfKey) => {
    if (shelf && !visibleOrder.some((m) => m.id === id)) {
      clearTransientFilters();
      const meta = META_BY_ID.get(id);
      if (meta && assessCompatibility(meta.entry, env).level === "exceeds") setWorksOnly(false);
    }
    setFocusedId(id);
    setSelectedShelf(shelf ? { shelf, id } : null);
    const meta = META_BY_ID.get(id);
    if (meta && familyOverrides.get(meta.familyId) === false) {
      setFamilyOverrides((prev) => new Map(prev).set(meta.familyId, true));
    }
    if (scrollIntoView) {
      requestAnimationFrame(() => {
        listRef.current?.querySelector<HTMLElement>(`#${optionIdFor(id)}`)?.scrollIntoView({ block: "nearest" });
      });
    }
  };

  const toggleShelfModel = (id: string, shelf: ShelfKey) => {
    if (selectedShelf?.shelf === shelf && selectedShelf.id === id && previewMeta?.id === id) {
      setSelectedShelf(null);
      if (id !== effectiveSelectedId) setFocusedId(effectiveSelectedId);
      return;
    }
    focusModel(id, true, shelf);
  };

  const handleModalKeyDown = (event: KeyboardEvent) => {
    if (event.isComposing) return;
    if (event.key === "Tab" && modalRef.current) {
      const focusables = [...modalRef.current.querySelectorAll<HTMLElement>(FOCUSABLE_SELECTOR)].filter((el) => el.offsetParent !== null);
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
    if ((event.key === "ArrowLeft" || event.key === "ArrowRight") && event.target instanceof HTMLButtonElement) {
      const group = event.target.closest(".picker-filter-chips, .picker-shelf-chips");
      if (group) {
        const items = [...group.querySelectorAll<HTMLButtonElement>("button:not([disabled])")];
        const idx = items.indexOf(event.target);
        if (idx >= 0 && items.length > 1) {
          event.preventDefault();
          const step = event.key === "ArrowRight" ? 1 : -1;
          items[(idx + step + items.length) % items.length].focus();
          return;
        }
      }
    }
    if ((event.key === "ArrowDown" || event.key === "ArrowUp") && visibleOrder.length > 0) {
      event.preventDefault();
      const idx = visibleOrder.findIndex((m) => m.id === previewMeta?.id);
      const step = event.key === "ArrowDown" ? 1 : -1;
      const target = visibleOrder[idx < 0 ? 0 : (idx + step + visibleOrder.length) % visibleOrder.length];
      if (target) focusModel(target.id, true);
      return;
    }
    if ((event.key === "Home" || event.key === "End") && event.target instanceof HTMLElement && listRef.current?.contains(event.target) && visibleOrder.length > 0) {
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
      } else if (target && (target.classList.contains("picker-variant") || target.classList.contains("picker-shelf-chip")) && target.dataset.modelId) {
        event.preventDefault();
        chooseModel(target.dataset.modelId);
      }
    }
  };

  const handleDeleteKept = async (item: PickerModelMeta) => {
    if (deletingId) return;
    setDeletingId(item.id);
    try {
      if (item.entry.hf) await deleteKeptModel(item.entry);
    } finally {
      setDeletingId(null);
    }
  };

  const triggerLabel = (effectiveSelectedId === "local" && activeModelName.value) || currentLabelFor(selectEl, effectiveSelectedId);

  return (
    <>
      <button ref={triggerRef} type="button" id="model-picker-trigger" class="picker-trigger" disabled={disabled} aria-label={t("picker.triggerAria", { model: triggerLabel }, locale)} aria-haspopup="dialog" aria-expanded={open} aria-controls={open ? "picker-dialog" : undefined} onClick={openModal}>
        <span class="picker-trigger-name">{triggerLabel}</span>
        <kbd class="picker-trigger-kbd" aria-hidden="true">{SHORTCUT_LABEL}</kbd>
      </button>

      {open && (
        <div class="picker-backdrop" role="presentation" onClick={(event) => { if (event.target === event.currentTarget) closeModal(true); }}>
          <div ref={modalRef} id="picker-dialog" class="picker-modal" role="dialog" aria-modal="true" aria-labelledby="picker-title" tabIndex={-1} onKeyDown={handleModalKeyDown}>
            <h2 id="picker-title" class="picker-sr-only">{t("picker.title", undefined, locale)}</h2>
            <div class="picker-header">
              <div class="picker-search-wrap">
                <input ref={searchRef} type="search" role="combobox" list={undefined} aria-expanded={families.length > 0 ? "true" : "false"} aria-controls="picker-model-list" aria-activedescendant={activeOptionId} aria-autocomplete="list" class="picker-search" value={query} placeholder={t("picker.searchPlaceholder", { count: PICKER_MODELS.length }, locale)} aria-label={t("picker.searchAria", undefined, locale)} onInput={(event) => { const next = event.currentTarget.value; setQuery(next); syncViewAfterFilter(next, tags, sizeBands, maker, keptOnly); }} />
                {query.length > 0 && (
                  <button type="button" class="picker-search-clear" aria-label={t("picker.clearSearch", undefined, locale)} onClick={() => { setQuery(""); syncViewAfterFilter("", tags, sizeBands, maker, keptOnly); searchRef.current?.focus(); }}>
                    <span aria-hidden="true">×</span>
                  </button>
                )}
              </div>
              {previewMeta && (
                <button
                  type="button"
                  class="picker-favorite-toggle"
                  aria-pressed={pinnedIds.includes(previewMeta.id) ? "true" : "false"}
                  aria-label={
                    pinnedIds.includes(previewMeta.id)
                      ? `Remove ${previewMeta.name} from favorites`
                      : `Add ${previewMeta.name} to favorites`
                  }
                  onClick={() => setPinnedIds(toggleFavoriteModel(previewMeta.id, storage))}
                >
                  <span aria-hidden="true">{pinnedIds.includes(previewMeta.id) ? "★" : "☆"}</span>
                </button>
              )}
              <button type="button" class="picker-close" onClick={() => closeModal(true)}>{t("picker.close", undefined, locale)}</button>
            </div>

            <ModelPickerShelves keptShelf={keptShelf} pinnedAndRecent={pinnedAndRecent} recommendedModels={RECOMMENDED_MODELS} pinnedIds={pinnedIds} selectedShelf={selectedShelf} previewId={previewMeta?.id} onToggleShelf={toggleShelfModel} onChooseModel={chooseModel} />

            <ModelPickerFilters
              tags={tags}
              sizeBands={sizeBands}
              maker={maker}
              worksOnly={worksOnly}
              keptOnly={keptOnly}
              keptCount={keptIds.size}
              sort={sort}
              hasActiveFilters={hasActiveFilters}
              tagCounts={tagCounts}
              sizeCounts={sizeCounts}
              makerCounts={makerCounts}
              onToggleTag={(tag) => { const next = tags.includes(tag) ? tags.filter((t) => t !== tag) : [...tags, tag]; setTags(next); syncViewAfterFilter(query, next, sizeBands, maker, keptOnly); }}
              onToggleSize={(band) => { const next = sizeBands.includes(band) ? sizeBands.filter((b) => b !== band) : [...sizeBands, band]; setSizeBands(next); syncViewAfterFilter(query, tags, next, maker, keptOnly); }}
              onWorksOnlyChange={setWorksOnly}
              onKeptOnlyChange={(next) => { setKeptOnly(next); syncViewAfterFilter(query, tags, sizeBands, maker, next); }}
              onMakerChange={(next) => { setMaker(next); syncViewAfterFilter(query, tags, sizeBands, next, keptOnly); }}
              onSortChange={setSort}
              onResetFilters={resetFilters}
            />

            <div class="picker-body">
              <ModelFamilyList
                listRef={listRef}
                families={families}
                worksOnly={worksOnly}
                allDevicesCount={allDevicesCount}
                hasActiveFilters={hasActiveFilters}
                env={env}
                keptIds={keptIds}
                pinnedIds={pinnedIds}
                effectiveSelectedId={effectiveSelectedId}
                previewId={previewMeta?.id}
                isFamilyExpanded={isFamilyExpanded}
                onToggleFamily={toggleFamily}
                onFocusModel={(id) => focusModel(id)}
                onChooseModel={chooseModel}
                onShowAllDevices={() => { setWorksOnly(false); requestAnimationFrame(() => (searchRef.current ?? modalRef.current)?.focus()); }}
                onResetFilters={resetFilters}
              />

              <ModelDetails
                previewRef={previewRef}
                previewScrolled={previewScrolled}
                previewMeta={previewMeta}
                previewCompat={previewCompat}
                effectiveSelectedId={effectiveSelectedId}
                isPinned={previewMeta ? pinnedIds.includes(previewMeta.id) : false}
                isKept={previewMeta ? keptIds.has(previewMeta.id) : false}
                deletingId={deletingId}
                onScroll={setPreviewScrolled}
                onChooseModel={chooseModel}
                onTogglePin={(id) => setPinnedIds(toggleFavoriteModel(id, storage))}
                onDeleteKept={handleDeleteKept}
              />
            </div>

            <div class="picker-footer">
              <span role="status" aria-live="polite" aria-atomic="true">
                {t("picker.showing", { shown: filtered.length, total: PICKER_MODELS.length, families: families.length }, locale)}
                <span class="picker-kbd-hint">{t("picker.kbdHint", undefined, locale)}</span>
              </span>
              <button type="button" class="picker-other-btn" onClick={openOtherRepository}>{t("picker.otherRepo", undefined, locale)}</button>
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
