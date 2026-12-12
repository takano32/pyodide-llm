// src/page/components/ModelCard.tsx (T890.2.1): Collapsible model family groups,
// variant cards, and empty-filter fallback actions for ModelPicker.
import type { RefObject } from "preact";
import {
  type PickerModelMeta,
  assessCompatibility,
  formatBytes,
  type groupByFamily,
} from "../../models/picker-meta.ts";
import type { detectDeviceEnv } from "../picker-state.ts";

export type PickerFamilyGroup = ReturnType<typeof groupByFamily>[number];
export type DeviceEnv = ReturnType<typeof detectDeviceEnv>;

export function optionIdFor(modelId: string): string {
  return `picker-opt-${modelId.replace(/[^a-zA-Z0-9_-]/g, "_")}`;
}

export function ModelCard({
  item,
  env,
  isKept,
  isCurrent,
  isPinned,
  isFocused,
  onFocus,
  onChoose,
}: {
  readonly item: PickerModelMeta;
  readonly env: DeviceEnv;
  readonly isKept: boolean;
  readonly isCurrent: boolean;
  readonly isPinned: boolean;
  readonly isFocused: boolean;
  readonly onFocus: (id: string) => void;
  readonly onChoose: (id: string) => void;
}) {
  const compat = assessCompatibility(item.entry, env);
  return (
    <button
      id={optionIdFor(item.id)}
      type="button"
      role="option"
      aria-selected={isFocused ? "true" : "false"}
      class="picker-variant"
      aria-current={isCurrent ? "true" : undefined}
      data-model-id={item.id}
      data-focused={String(isFocused)}
      data-selected={String(isCurrent)}
      title="Click to preview · Double-click or Enter to load"
      onClick={() => onFocus(item.id)}
      onDblClick={() => onChoose(item.id)}
    >
      <span class="picker-variant-label">
        {isPinned && <span aria-hidden="true">★ </span>}
        {item.variantLabel}
      </span>
      <span class="picker-variant-badges">
        {isCurrent && <span class="picker-badge picker-badge-current">Current</span>}
        {isKept && <span class="picker-badge">OPFS</span>}
        <span class="picker-badge picker-badge-device" data-device-class={item.deviceClass}>
          {item.deviceClassLabel}
        </span>
        <span class="picker-badge" data-level={compat.level}>
          {compat.label}
        </span>
        <span class="picker-family-meta">{formatBytes(item.downloadBytes)}</span>
      </span>
    </button>
  );
}

export function ModelFamilyList({
  listRef,
  families,
  worksOnly,
  allDevicesCount,
  hasActiveFilters,
  env,
  keptIds,
  pinnedIds,
  effectiveSelectedId,
  previewId,
  isFamilyExpanded,
  onToggleFamily,
  onFocusModel,
  onChooseModel,
  onShowAllDevices,
  onResetFilters,
}: {
  readonly listRef: RefObject<HTMLDivElement | null>;
  readonly families: readonly PickerFamilyGroup[];
  readonly worksOnly: boolean;
  readonly allDevicesCount: number;
  readonly hasActiveFilters: boolean;
  readonly env: DeviceEnv;
  readonly keptIds: ReadonlySet<string>;
  readonly pinnedIds: readonly string[];
  readonly effectiveSelectedId: string;
  readonly previewId: string | undefined;
  readonly isFamilyExpanded: (family: PickerFamilyGroup) => boolean;
  readonly onToggleFamily: (family: PickerFamilyGroup) => void;
  readonly onFocusModel: (id: string) => void;
  readonly onChooseModel: (id: string) => void;
  readonly onShowAllDevices: () => void;
  readonly onResetFilters: () => void;
}) {
  return (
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
              <button type="button" class="picker-pin-btn" onClick={onShowAllDevices}>
                Show all devices ({allDevicesCount})
              </button>
            )}
            {hasActiveFilters && (
              <button type="button" class="picker-pin-btn" onClick={onResetFilters}>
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
                onClick={() => onToggleFamily(family)}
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
                  {family.models.map((item) => (
                    <ModelCard
                      key={item.id}
                      item={item}
                      env={env}
                      isKept={keptIds.has(item.id)}
                      isCurrent={item.id === effectiveSelectedId}
                      isPinned={pinnedIds.includes(item.id)}
                      isFocused={item.id === previewId}
                      onFocus={onFocusModel}
                      onChoose={onChooseModel}
                    />
                  ))}
                </div>
              )}
            </section>
          );
        })
      )}
    </div>
  );
}
