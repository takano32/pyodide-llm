// src/page/components/ModelPickerFilters.tsx (T890.2.1): Quick-selection shelves,
// tag/size chips, boolean switches, maker dropdown, and sort controls for ModelPicker.
import {
  PICKER_MAKERS,
  PICKER_MODELS,
  type PickerModelMeta,
  type PickerSort,
  type PickerTag,
  type SizeBand,
} from "../../models/picker-meta.ts";

export type ShelfKey = "saved" | "pinned" | "recommended";

export interface ShelfSelection {
  readonly shelf: ShelfKey;
  readonly id: string;
}

const ALL_TAG_LABELS: readonly { readonly tag: PickerTag; readonly label: string }[] = [
  { tag: "japanese", label: "Japanese" },
  { tag: "thinking", label: "Thinking" },
  { tag: "vision", label: "Vision" },
  { tag: "translation", label: "Translation" },
  { tag: "judge", label: "Judge" },
  { tag: "site", label: "Built-in" },
];

export const TAG_LABELS = ALL_TAG_LABELS.filter(({ tag }) => PICKER_MODELS.some((m) => m.tags.includes(tag)));

export const SIZE_LABELS: readonly { readonly band: SizeBand; readonly label: string }[] = [
  { band: "tiny", label: "< 100 MB" },
  { band: "small", label: "100-500 MB" },
  { band: "medium", label: "0.5-2 GB" },
  { band: "large", label: "2 GB+" },
];

export function parseSort(value: string): PickerSort {
  if (value === "size-asc" || value === "size-desc" || value === "name") return value;
  return "recommended";
}

function FilterChip({
  label,
  active,
  count,
  onClick,
}: {
  readonly label: string;
  readonly active: boolean;
  readonly count: number;
  readonly onClick: () => void;
}) {
  return (
    <button
      type="button"
      class="picker-chip"
      aria-pressed={active ? "true" : "false"}
      data-active={active ? "true" : "false"}
      data-empty={String(!active && count === 0)}
      onClick={onClick}
    >
      {active && <span aria-hidden="true">✓ </span>}
      {label}
      <span class="picker-chip-count" aria-hidden="true">
        {count}
      </span>
    </button>
  );
}

function ToggleSwitch({
  label,
  checked,
  count,
  onChange,
}: {
  readonly label: string;
  readonly checked: boolean;
  readonly count?: number;
  readonly onChange: (next: boolean) => void;
}) {
  return (
    <button
      type="button"
      role="switch"
      aria-checked={checked ? "true" : "false"}
      class="picker-switch"
      data-checked={checked ? "true" : "false"}
      onClick={() => onChange(!checked)}
    >
      <span class="picker-switch-track" aria-hidden="true">
        <span class="picker-switch-thumb" />
      </span>
      <span class="picker-switch-label">{label}</span>
      {count !== undefined && (
        <span class="picker-chip-count" aria-hidden="true">
          {count}
        </span>
      )}
    </button>
  );
}

export function ModelPickerShelves({
  keptShelf,
  pinnedAndRecent,
  recommendedModels,
  pinnedIds,
  selectedShelf,
  previewId,
  onToggleShelf,
  onChooseModel,
}: {
  readonly keptShelf: readonly PickerModelMeta[];
  readonly pinnedAndRecent: readonly PickerModelMeta[];
  readonly recommendedModels: readonly PickerModelMeta[];
  readonly pinnedIds: readonly string[];
  readonly selectedShelf: ShelfSelection | null;
  readonly previewId: string | undefined;
  readonly onToggleShelf: (id: string, shelf: ShelfKey) => void;
  readonly onChooseModel: (id: string) => void;
}) {
  return (
    <div class="picker-shelves" role="group" aria-label="Quick model selection">
      {(
        [
          { shelf: "saved", labelId: "picker-shelf-saved", title: "Saved (OPFS)", items: keptShelf.slice(0, 8) },
          { shelf: "pinned", labelId: "picker-shelf-pinned", title: "Pinned / Recent", items: pinnedAndRecent.slice(0, 8) },
          { shelf: "recommended", labelId: "picker-shelf-rec", title: "Recommended", items: recommendedModels },
        ] as const
      )
        .filter((row) => row.items.length > 0)
        .map(({ shelf, labelId, title, items }) => (
          <div key={shelf} class="picker-shelf-row" role="group" aria-labelledby={labelId}>
            <span id={labelId} class="picker-shelf-label">
              {title}
            </span>
            {items.map((item) => {
              const isShelfSelected =
                selectedShelf?.shelf === shelf && selectedShelf.id === item.id && previewId === item.id;
              return (
                <button
                  key={item.id}
                  type="button"
                  aria-pressed={isShelfSelected ? "true" : "false"}
                  class="picker-shelf-chip"
                  data-model-id={item.id}
                  data-selected={String(isShelfSelected)}
                  title="Click to toggle preview · Double-click or Enter to load"
                  onClick={() => onToggleShelf(item.id, shelf)}
                  onDblClick={() => onChooseModel(item.id)}
                >
                  {shelf === "pinned" && pinnedIds.includes(item.id) && <span aria-hidden="true">★ </span>}
                  {item.name}
                </button>
              );
            })}
          </div>
        ))}
    </div>
  );
}

export function ModelPickerFilters({
  tags,
  sizeBands,
  maker,
  worksOnly,
  keptOnly,
  keptCount,
  sort,
  hasActiveFilters,
  tagCounts,
  sizeCounts,
  makerCounts,
  onToggleTag,
  onToggleSize,
  onWorksOnlyChange,
  onKeptOnlyChange,
  onMakerChange,
  onSortChange,
  onResetFilters,
}: {
  readonly tags: readonly PickerTag[];
  readonly sizeBands: readonly SizeBand[];
  readonly maker: string;
  readonly worksOnly: boolean;
  readonly keptOnly: boolean;
  readonly keptCount: number;
  readonly sort: PickerSort;
  readonly hasActiveFilters: boolean;
  readonly tagCounts: ReadonlyMap<PickerTag, number>;
  readonly sizeCounts: ReadonlyMap<SizeBand, number>;
  readonly makerCounts: ReadonlyMap<string, number>;
  readonly onToggleTag: (tag: PickerTag) => void;
  readonly onToggleSize: (band: SizeBand) => void;
  readonly onWorksOnlyChange: (next: boolean) => void;
  readonly onKeptOnlyChange: (next: boolean) => void;
  readonly onMakerChange: (next: string) => void;
  readonly onSortChange: (next: PickerSort) => void;
  readonly onResetFilters: () => void;
}) {
  return (
    <div id="picker-filter-panel" class="picker-controls">
      <div class="picker-chips-row">
        {TAG_LABELS.map(({ tag, label }) => (
          <FilterChip
            key={tag}
            label={label}
            active={tags.includes(tag)}
            count={tagCounts.get(tag) ?? 0}
            onClick={() => onToggleTag(tag)}
          />
        ))}
        <span class="picker-divider" aria-hidden="true" />
        {SIZE_LABELS.map(({ band, label }) => (
          <FilterChip
            key={band}
            label={label}
            active={sizeBands.includes(band)}
            count={sizeCounts.get(band) ?? 0}
            onClick={() => onToggleSize(band)}
          />
        ))}
      </div>

      <div class="picker-meta-controls">
        <ToggleSwitch label="Works on this device" checked={worksOnly} onChange={onWorksOnlyChange} />
        {keptCount > 0 && (
          <ToggleSwitch label="Saved only" checked={keptOnly} count={keptCount} onChange={onKeptOnlyChange} />
        )}
        <select
          class="picker-maker"
          aria-label="Filter by maker"
          value={maker}
          onChange={(event) => onMakerChange(event.currentTarget.value)}
        >
          <option value="">All makers</option>
          {PICKER_MAKERS.filter((item) => (makerCounts.get(item.id) ?? 0) > 0 || item.id === maker).map((item) => (
            <option key={item.id} value={item.id}>
              {item.label} ({makerCounts.get(item.id) ?? 0})
            </option>
          ))}
        </select>
        <select
          class="picker-sort"
          aria-label="Sort models"
          value={sort}
          onChange={(event) => onSortChange(parseSort(event.currentTarget.value))}
        >
          <option value="recommended">Recommended</option>
          <option value="size-asc">Smallest first</option>
          <option value="size-desc">Largest first</option>
          <option value="name">Name (A-Z)</option>
        </select>
        {hasActiveFilters && (
          <button type="button" class="picker-clear-btn" onClick={onResetFilters}>
            Clear
          </button>
        )}
      </div>
    </div>
  );
}
