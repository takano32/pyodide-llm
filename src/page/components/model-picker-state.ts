// src/page/components/model-picker-state.ts (T3163.2.2): Filter, selection, shelf, and action state hook
// extracted from ModelPicker.tsx.
import type { RefObject } from "preact";
import { useEffect, useMemo, useState } from "preact/hooks";
import { DEFAULT_INDEX_MODEL } from "../../models/catalog-index.ts";
import {
  PICKER_MODELS,
  type PickerModelMeta,
  type PickerSort,
  type PickerTag,
  type SizeBand,
  assessCompatibility,
  filterAndSortModels,
} from "../../models/picker-meta.ts";
import { OTHER } from "../choosing.ts";
import { keepsHere } from "../list.ts";
import {
  browserStorage,
  detectDeviceEnv,
  loadFavoriteModels,
  loadRecentModels,
  recordRecentModel,
} from "../picker-state.ts";
import { activeModelId, keptModelIds } from "../store.ts";
import { optionIdFor } from "./ModelCard.tsx";
import type { ShelfKey, ShelfSelection } from "./ModelPickerFilters.tsx";
import {
  META_BY_ID,
  computePickerFacetCounts,
  computePinnedAndRecentModels,
  defaultShelfForModel,
  hasFinePointer,
} from "./model-picker-catalog.ts";

export type ModelPickerStateArgs = {
  readonly selectEl: HTMLSelectElement;
  readonly open: boolean;
  readonly offline: boolean;
  readonly closeModal: (restoreFocus?: boolean) => void;
  readonly searchRef: RefObject<HTMLInputElement | null>;
  readonly modalRef: RefObject<HTMLDivElement | null>;
  readonly listRef: RefObject<HTMLDivElement | null>;
  readonly previewRef: RefObject<HTMLElement | null>;
};

export function useModelPickerState(args: ModelPickerStateArgs) {
  const { selectEl, open, offline, closeModal, searchRef, modalRef, listRef, previewRef } = args;
  const storage = useMemo(() => browserStorage(), []);
  const [selectedId, setSelectedId] = useState(() => selectEl.value || activeModelId.value || DEFAULT_INDEX_MODEL.id);
  const [focusedId, setFocusedId] = useState(() => selectEl.value || activeModelId.value || DEFAULT_INDEX_MODEL.id);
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
  const [selectedShelf, setSelectedShelf] = useState<ShelfSelection | null>(null);

  const keptIds = keptModelIds.value;
  const effectiveSelectedId = activeModelId.value || selectedId;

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

  const env = useMemo(() => detectDeviceEnv(keepsHere), [open]);
  const filtered = useMemo(
    () => filterAndSortModels(PICKER_MODELS, { query, tags, sizeBands, maker, worksOnly, keptOnly, keptIds, sort }, env),
    [query, tags, sizeBands, maker, worksOnly, keptOnly, keptIds, sort, env],
  );
  const counts = useMemo(
    () => computePickerFacetCounts({ open, query, tags, sizeBands, maker, worksOnly, keptOnly, keptIds, sort, env }, filtered.length),
    [open, query, tags, sizeBands, maker, worksOnly, keptOnly, keptIds, sort, env, filtered.length],
  );
  const keptShelf = useMemo(() => PICKER_MODELS.filter((m) => keptIds.has(m.id)), [keptIds]);
  const pinnedAndRecent = useMemo(() => computePinnedAndRecentModels(pinnedIds, recentIds), [pinnedIds, recentIds]);

  const clearTransientFilters = () => {
    setQuery("");
    setTags([]);
    setSizeBands([]);
    setMaker("");
    setKeptOnly(offline && keptIds.size > 0);
  };

  const prepareForOpen = () => {
    clearTransientFilters();
    setFocusedId(effectiveSelectedId);
    setSelectedShelf(defaultShelfForModel(effectiveSelectedId, keptIds, pinnedIds, recentIds));
    setFamilyOverrides(new Map());
  };

  const restoreDefaultView = () => {
    setFamilyOverrides(new Map());
    setFocusedId(effectiveSelectedId);
    setSelectedShelf(defaultShelfForModel(effectiveSelectedId, keptIds, pinnedIds, recentIds));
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

  const focusModel = (
    id: string,
    visibleOrder: readonly PickerModelMeta[],
    scrollIntoView = false,
    shelf?: ShelfKey,
  ) => {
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

  const isSearching = query.trim().length > 0 || tags.length > 0 || sizeBands.length > 0 || maker.length > 0 || keptOnly;
  const hasActiveFilters = isSearching || !worksOnly || sort !== "recommended";

  return {
    storage,
    focusedId,
    setFocusedId,
    query,
    setQuery,
    tags,
    setTags,
    sizeBands,
    setSizeBands,
    maker,
    setMaker,
    worksOnly,
    setWorksOnly,
    keptOnly,
    setKeptOnly,
    sort,
    setSort,
    familyOverrides,
    setFamilyOverrides,
    recentIds,
    pinnedIds,
    setPinnedIds,
    previewScrolled,
    setPreviewScrolled,
    selectedShelf,
    setSelectedShelf,
    keptIds,
    effectiveSelectedId,
    env,
    filtered,
    counts,
    keptShelf,
    pinnedAndRecent,
    isSearching,
    hasActiveFilters,
    prepareForOpen,
    resetFilters,
    syncViewAfterFilter,
    chooseModel,
    openOtherRepository,
    focusModel,
  };
}
