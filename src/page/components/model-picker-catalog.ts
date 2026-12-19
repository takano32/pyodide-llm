// src/page/components/model-picker-catalog.ts (T3163.2.2): Pure catalog lookup, facet counts,
// and derived view-model helpers extracted from ModelPicker.tsx.
import { DEFAULT_INDEX_MODEL } from "../../models/catalog-index.ts";
import {
  PICKER_MODELS,
  type DeviceEnv,
  type PickerModelMeta,
  type PickerSort,
  type PickerTag,
  type SizeBand,
  assessCompatibility,
  filterAndSortModels,
  groupByFamily,
} from "../../models/picker-meta.ts";
import { sortWithPinnedModels } from "../picker-state.ts";
import { optionIdFor } from "./ModelCard.tsx";
import { SIZE_LABELS, TAG_LABELS, type ShelfSelection } from "./ModelPickerFilters.tsx";

export const META_BY_ID = new Map<string, PickerModelMeta>(PICKER_MODELS.map((m) => [m.id, m]));
export const RECOMMENDED_MODELS = PICKER_MODELS.filter((m) => m.recommended !== undefined);

export function currentLabelFor(selectEl: HTMLSelectElement, currentId: string): string {
  const known = META_BY_ID.get(currentId);
  if (known) return known.name;
  const selected = selectEl.selectedOptions[0];
  if (selected?.textContent) return selected.textContent.split(" — ")[0] ?? selected.textContent;
  return DEFAULT_INDEX_MODEL.name;
}

export function hasFinePointer(): boolean {
  return typeof matchMedia === "function" ? matchMedia("(pointer: fine)").matches : true;
}

export function defaultShelfForModel(
  id: string,
  keptIds: ReadonlySet<string>,
  pinnedIds: readonly string[],
  recentIds: readonly string[],
): ShelfSelection | null {
  if (!META_BY_ID.has(id)) return null;
  if (keptIds.has(id)) return { shelf: "saved", id };
  if (pinnedIds.includes(id) || recentIds.includes(id)) return { shelf: "pinned", id };
  if (RECOMMENDED_MODELS.some((m) => m.id === id)) return { shelf: "recommended", id };
  return null;
}

export type PickerFilterInputs = {
  readonly open: boolean;
  readonly query: string;
  readonly tags: readonly PickerTag[];
  readonly sizeBands: readonly SizeBand[];
  readonly maker: string;
  readonly worksOnly: boolean;
  readonly keptOnly: boolean;
  readonly keptIds: ReadonlySet<string>;
  readonly sort: PickerSort;
  readonly env: DeviceEnv;
};

export function computePickerFacetCounts(input: PickerFilterInputs, filteredLength: number) {
  const { open, query, tags, sizeBands, maker, worksOnly, keptOnly, keptIds, env } = input;
  const tagCounts = new Map<PickerTag, number>();
  const sizeCounts = new Map<SizeBand, number>();
  const makerCounts = new Map<string, number>();
  if (!open) {
    return { allDevicesCount: 0, tagCounts, sizeCounts, makerCounts };
  }

  const allDevicesCount = worksOnly
    ? filterAndSortModels(PICKER_MODELS, { query, tags, sizeBands, maker, worksOnly: false, keptOnly, keptIds }, env).length
    : filteredLength;

  for (const { tag } of TAG_LABELS) {
    const nextTags = tags.includes(tag) ? tags : [...tags, tag];
    tagCounts.set(tag, filterAndSortModels(PICKER_MODELS, { query, tags: nextTags, sizeBands, maker, worksOnly, keptOnly, keptIds }, env).length);
  }

  const sizeBase = filterAndSortModels(PICKER_MODELS, { query, tags, sizeBands: [], maker, worksOnly, keptOnly, keptIds }, env);
  for (const { band } of SIZE_LABELS) {
    sizeCounts.set(band, sizeBase.filter((m) => m.sizeBand === band).length);
  }

  const makerBase = filterAndSortModels(PICKER_MODELS, { query, tags, sizeBands, maker: "", worksOnly, keptOnly, keptIds }, env);
  for (const item of makerBase) {
    makerCounts.set(item.makerId, (makerCounts.get(item.makerId) ?? 0) + 1);
  }

  return { allDevicesCount, tagCounts, sizeCounts, makerCounts };
}

export function computePinnedAndRecentModels(
  pinnedIds: readonly string[],
  recentIds: readonly string[],
): readonly PickerModelMeta[] {
  const allowed = new Set([...pinnedIds, ...recentIds]);
  return sortWithPinnedModels(
    PICKER_MODELS.filter((m) => allowed.has(m.id)),
    pinnedIds,
    recentIds,
  );
}

export function computePreviewSelection(
  orderedFiltered: readonly PickerModelMeta[],
  sort: PickerSort,
  focusedId: string,
  familyOverrides: ReadonlyMap<string, boolean>,
  env: DeviceEnv,
) {
  const families = groupByFamily(orderedFiltered, sort);
  const visibleOrder = families.flatMap((f) => f.models);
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
  return { families, visibleOrder, previewMeta, previewCompat, activeOptionId };
}
