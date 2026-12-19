// src/page/components/ModelPicker.tsx (T800.2-T800.4, T890.2.1, T3163.2.2): Command Palette model picker
// orchestrating keyboard/dialog state across ModelPickerFilters, ModelCard, and ModelDetails.
import "../../styles/picker.css";
import { render } from "preact";
import { useEffect, useMemo, useRef, useState } from "preact/hooks";
import { PICKER_MODELS, type PickerModelMeta } from "../../models/picker-meta.ts";
import { getLocale, onLocaleChange, t } from "../i18n.ts";
import { deleteKeptModel } from "../list.ts";
import { OFFLINE_KEPT_FILTER_EVENT, resolveOfflineKeptOnlyFilter } from "../offline.ts";
import { sortWithPinnedModels, toggleFavoriteModel } from "../picker-state.ts";
import { activeModelName, isGenerating, isOffline, keptModelIds } from "../store.ts";
import { ModelFamilyList } from "./ModelCard.tsx";
import { ModelDetails } from "./ModelDetails.tsx";
import { ModelPickerFilters, ModelPickerShelves, type ShelfKey } from "./ModelPickerFilters.tsx";
import {
  RECOMMENDED_MODELS,
  computePreviewSelection,
  currentLabelFor,
  hasFinePointer,
} from "./model-picker-catalog.ts";
import {
  activatePickerEnter,
  jumpVisibleModelEdge,
  moveChipGroupFocus,
  stepVisibleModelFocus,
  trapModalFocus,
} from "./model-picker-keyboard.ts";
import { useModelPickerState } from "./model-picker-state.ts";

const IS_MAC = typeof navigator === "object" && /Mac|iPhone|iPad/.test(navigator.platform ?? "");
const SHORTCUT_LABEL = IS_MAC ? "⌘K" : "Ctrl K";

export function ModelPicker({ selectEl }: { readonly selectEl: HTMLSelectElement }) {
  const [open, setOpen] = useState(false);
  const [locale, setLocaleState] = useState(getLocale);
  const [deletingId, setDeletingId] = useState<string | null>(null);
  const triggerRef = useRef<HTMLButtonElement>(null);
  const modalRef = useRef<HTMLDivElement>(null);
  const searchRef = useRef<HTMLInputElement>(null);
  const listRef = useRef<HTMLDivElement>(null);
  const previewRef = useRef<HTMLElement>(null);
  const previousFocusRef = useRef<HTMLElement | null>(null);
  const autoEnabledByOfflineRef = useRef(false);

  const offline = isOffline.value;
  const disabled = isGenerating.value || selectEl.disabled;

  const closeModal = (restoreFocus = true) => {
    setOpen(false);
    if (restoreFocus) {
      const target = previousFocusRef.current && document.contains(previousFocusRef.current)
        ? previousFocusRef.current
        : triggerRef.current;
      requestAnimationFrame(() => target?.focus());
    }
  };

  const state = useModelPickerState({ selectEl, open, offline, closeModal, searchRef, modalRef, listRef, previewRef });

  const openModal = () => {
    if (disabled) return;
    previousFocusRef.current = document.activeElement instanceof HTMLElement ? document.activeElement : triggerRef.current;
    state.prepareForOpen();
    setOpen(true);
  };

  useEffect(() => onLocaleChange(setLocaleState), []);

  useEffect(() => {
    state.setKeptOnly((prevKeptOnly) => {
      const next = resolveOfflineKeptOnlyFilter(
        { keptOnly: prevKeptOnly, autoEnabledByOffline: autoEnabledByOfflineRef.current },
        { offline, keptCount: state.keptIds.size },
      );
      autoEnabledByOfflineRef.current = next.autoEnabledByOffline;
      return next.keptOnly;
    });
  }, [offline, state.keptIds.size]);

  useEffect(() => {
    const onOfflineFilter = () => {
      if (keptModelIds.value.size > 0) {
        autoEnabledByOfflineRef.current = true;
        state.setKeptOnly(true);
      }
    };
    window.addEventListener(OFFLINE_KEPT_FILTER_EVENT, onOfflineFilter);
    return () => window.removeEventListener(OFFLINE_KEPT_FILTER_EVENT, onOfflineFilter);
  }, []);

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
        if (event.target === searchRef.current && state.query.length > 0) {
          state.setQuery("");
          state.syncViewAfterFilter("", state.tags, state.sizeBands, state.maker, state.keptOnly);
          return;
        }
        closeModal(true);
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [open, disabled, state.query, state.tags, state.sizeBands, state.maker, state.keptOnly, state.effectiveSelectedId, state.keptIds, state.pinnedIds, state.recentIds]);

  useEffect(() => {
    if (!open) return;
    requestAnimationFrame(() => (hasFinePointer() ? searchRef.current : modalRef.current)?.focus());
  }, [open]);

  const orderedFiltered = useMemo(
    () => sortWithPinnedModels(state.filtered, state.pinnedIds, state.recentIds),
    [state.filtered, state.pinnedIds, state.recentIds],
  );
  const { families, visibleOrder, previewMeta, previewCompat, activeOptionId } = useMemo(
    () => computePreviewSelection(orderedFiltered, state.sort, state.focusedId, state.familyOverrides, state.env),
    [orderedFiltered, state.sort, state.focusedId, state.familyOverrides, state.env],
  );

  const focusModel = (id: string, scrollIntoView = false, shelf?: ShelfKey) =>
    state.focusModel(id, visibleOrder, scrollIntoView, shelf);

  const isFamilyExpanded = (family: (typeof families)[number]) => {
    const override = state.familyOverrides.get(family.familyId);
    if (override !== undefined) return override;
    const hasActive = family.models.some((m) => m.id === state.effectiveSelectedId || m.id === previewMeta?.id);
    return state.isSearching || family.models.length === 1 || hasActive;
  };

  const toggleFamily = (family: (typeof families)[number]) => {
    state.setFamilyOverrides((prev) => new Map(prev).set(family.familyId, !isFamilyExpanded(family)));
  };

  const toggleShelfModel = (id: string, shelf: ShelfKey) => {
    if (state.selectedShelf?.shelf === shelf && state.selectedShelf.id === id && previewMeta?.id === id) {
      state.setSelectedShelf(null);
      if (id !== state.effectiveSelectedId) state.setFocusedId(state.effectiveSelectedId);
      return;
    }
    focusModel(id, true, shelf);
  };

  const handleModalKeyDown = (event: KeyboardEvent) => {
    if (event.isComposing) return;
    if (event.key === "Tab" && trapModalFocus(modalRef.current, event)) return;
    if (event.target instanceof HTMLSelectElement) return;
    if ((event.key === "ArrowLeft" || event.key === "ArrowRight") && moveChipGroupFocus(event.target, event.key === "ArrowRight" ? 1 : -1, event)) return;
    if ((event.key === "ArrowDown" || event.key === "ArrowUp") && stepVisibleModelFocus(visibleOrder, previewMeta?.id, event.key === "ArrowDown" ? 1 : -1, focusModel, event)) return;
    if ((event.key === "Home" || event.key === "End") && jumpVisibleModelEdge(visibleOrder, event.target, listRef.current, event.key === "End", focusModel, event)) return;
    if (event.key === "Enter") activatePickerEnter(event.target, searchRef.current, previewMeta?.id, state.chooseModel, event);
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

  const triggerLabel = (state.effectiveSelectedId === "local" && activeModelName.value) || currentLabelFor(selectEl, state.effectiveSelectedId);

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
                <input ref={searchRef} type="search" role="combobox" list={undefined} aria-expanded={families.length > 0 ? "true" : "false"} aria-controls="picker-model-list" aria-activedescendant={activeOptionId} aria-autocomplete="list" class="picker-search" value={state.query} placeholder={t("picker.searchPlaceholder", { count: PICKER_MODELS.length }, locale)} aria-label={t("picker.searchAria", undefined, locale)} onInput={(event) => { const next = event.currentTarget.value; state.setQuery(next); state.syncViewAfterFilter(next, state.tags, state.sizeBands, state.maker, state.keptOnly); }} />
                {state.query.length > 0 && (
                  <button type="button" class="picker-search-clear" aria-label={t("picker.clearSearch", undefined, locale)} onClick={() => { state.setQuery(""); state.syncViewAfterFilter("", state.tags, state.sizeBands, state.maker, state.keptOnly); searchRef.current?.focus(); }}>
                    <span aria-hidden="true">×</span>
                  </button>
                )}
              </div>
              {previewMeta && (
                <button type="button" class="picker-favorite-toggle" aria-pressed={state.pinnedIds.includes(previewMeta.id) ? "true" : "false"} aria-label={state.pinnedIds.includes(previewMeta.id) ? `Remove ${previewMeta.name} from favorites` : `Add ${previewMeta.name} to favorites`} onClick={() => state.setPinnedIds(toggleFavoriteModel(previewMeta.id, state.storage))}>
                  <span aria-hidden="true">{state.pinnedIds.includes(previewMeta.id) ? "★" : "☆"}</span>
                </button>
              )}
              <button type="button" class="picker-close" onClick={() => closeModal(true)}>{t("picker.close", undefined, locale)}</button>
            </div>

            <ModelPickerShelves keptShelf={state.keptShelf} pinnedAndRecent={state.pinnedAndRecent} recommendedModels={RECOMMENDED_MODELS} pinnedIds={state.pinnedIds} selectedShelf={state.selectedShelf} previewId={previewMeta?.id} onToggleShelf={toggleShelfModel} onChooseModel={state.chooseModel} />

            <ModelPickerFilters
              tags={state.tags} sizeBands={state.sizeBands} maker={state.maker} worksOnly={state.worksOnly} keptOnly={state.keptOnly} keptCount={state.keptIds.size} sort={state.sort} hasActiveFilters={state.hasActiveFilters} tagCounts={state.counts.tagCounts} sizeCounts={state.counts.sizeCounts} makerCounts={state.counts.makerCounts}
              onToggleTag={(tag) => { const next = state.tags.includes(tag) ? state.tags.filter((item) => item !== tag) : [...state.tags, tag]; state.setTags(next); state.syncViewAfterFilter(state.query, next, state.sizeBands, state.maker, state.keptOnly); }}
              onToggleSize={(band) => { const next = state.sizeBands.includes(band) ? state.sizeBands.filter((b) => b !== band) : [...state.sizeBands, band]; state.setSizeBands(next); state.syncViewAfterFilter(state.query, state.tags, next, state.maker, state.keptOnly); }}
              onWorksOnlyChange={state.setWorksOnly}
              onKeptOnlyChange={(next) => { state.setKeptOnly(next); state.syncViewAfterFilter(state.query, state.tags, state.sizeBands, state.maker, next); }}
              onMakerChange={(next) => { state.setMaker(next); state.syncViewAfterFilter(state.query, state.tags, state.sizeBands, next, state.keptOnly); }}
              onSortChange={state.setSort}
              onResetFilters={state.resetFilters}
            />

            <div class="picker-body">
              <ModelFamilyList
                listRef={listRef} families={families} worksOnly={state.worksOnly} allDevicesCount={state.counts.allDevicesCount} hasActiveFilters={state.hasActiveFilters} env={state.env} keptIds={state.keptIds} pinnedIds={state.pinnedIds} effectiveSelectedId={state.effectiveSelectedId} previewId={previewMeta?.id} isFamilyExpanded={isFamilyExpanded} onToggleFamily={toggleFamily} onFocusModel={(id) => focusModel(id)} onChooseModel={state.chooseModel}
                onShowAllDevices={() => { state.setWorksOnly(false); requestAnimationFrame(() => (searchRef.current ?? modalRef.current)?.focus()); }}
                onResetFilters={state.resetFilters}
              />
              <ModelDetails
                previewRef={previewRef} previewScrolled={state.previewScrolled} previewMeta={previewMeta} previewCompat={previewCompat} effectiveSelectedId={state.effectiveSelectedId} isPinned={previewMeta ? state.pinnedIds.includes(previewMeta.id) : false} isKept={previewMeta ? state.keptIds.has(previewMeta.id) : false} deletingId={deletingId} onScroll={state.setPreviewScrolled} onChooseModel={state.chooseModel} onTogglePin={(id) => state.setPinnedIds(toggleFavoriteModel(id, state.storage))} onDeleteKept={handleDeleteKept}
              />
            </div>

            <div class="picker-footer">
              <span role="status" aria-live="polite" aria-atomic="true">
                {t("picker.showing", { shown: state.filtered.length, total: PICKER_MODELS.length, families: families.length }, locale)}
                <span class="picker-kbd-hint">{t("picker.kbdHint", undefined, locale)}</span>
              </span>
              <button type="button" class="picker-other-btn" onClick={state.openOtherRepository}>{t("picker.otherRepo", undefined, locale)}</button>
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
