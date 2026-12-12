// src/page/components/ModelDetails.tsx (T890.2.1): Sticky spec preview pane,
// compatibility details, pin/load actions, and OPFS deletion for ModelPicker.
import type { RefObject } from "preact";
import {
  type PickerModelMeta,
  type assessCompatibility,
  formatBytes,
} from "../../models/picker-meta.ts";

export type ModelCompatibility = ReturnType<typeof assessCompatibility>;

export function ModelDetails({
  previewRef,
  previewScrolled,
  previewMeta,
  previewCompat,
  effectiveSelectedId,
  isPinned,
  isKept,
  deletingId,
  onScroll,
  onChooseModel,
  onTogglePin,
  onDeleteKept,
}: {
  readonly previewRef: RefObject<HTMLElement | null>;
  readonly previewScrolled: boolean;
  readonly previewMeta: PickerModelMeta | undefined;
  readonly previewCompat: ModelCompatibility | undefined;
  readonly effectiveSelectedId: string;
  readonly isPinned: boolean;
  readonly isKept: boolean;
  readonly deletingId: string | null;
  readonly onScroll: (scrolled: boolean) => void;
  readonly onChooseModel: (id: string) => void;
  readonly onTogglePin: (id: string) => void;
  readonly onDeleteKept: (item: PickerModelMeta) => Promise<void>;
}) {
  return (
    <aside
      ref={previewRef}
      class="picker-preview"
      aria-label="Model details"
      onScroll={(event) => onScroll(event.currentTarget.scrollTop > 4)}
    >
      {previewMeta && previewCompat ? (
        <>
          <div class="picker-preview-sticky" data-scrolled={String(previewScrolled)}>
            <h3 class="picker-preview-title">{previewMeta.name}</h3>
            <div class="picker-preview-actions">
              <button
                type="button"
                class="picker-load-btn"
                onClick={() => onChooseModel(previewMeta.id)}
              >
                {previewMeta.id === effectiveSelectedId ? "Reload model" : "Load model"}
              </button>
              <button
                type="button"
                class="picker-pin-btn"
                aria-pressed={isPinned ? "true" : "false"}
                onClick={() => onTogglePin(previewMeta.id)}
              >
                {isPinned ? "Unpin" : "Pin"}
              </button>
              {isKept && (
                <button
                  type="button"
                  class="picker-delete-btn"
                  disabled={deletingId === previewMeta.id}
                  onClick={() => {
                    void onDeleteKept(previewMeta);
                  }}
                >
                  {deletingId === previewMeta.id ? "Deleting..." : "Delete"}
                </button>
              )}
            </div>
          </div>
          <p class="picker-preview-note">{previewMeta.note}</p>
          <div class="picker-preview-tags">
            <span class="picker-badge picker-badge-device" data-device-class={previewMeta.deviceClass}>
              {previewMeta.deviceClassLabel}
            </span>
            <span class="picker-badge" data-level={previewCompat.level}>
              {previewCompat.label}
            </span>
            {previewCompat.bufferWarning && (
              <span class="picker-badge picker-badge-buffer">GPU buffer limit</span>
            )}
            {isKept && <span class="picker-badge">Saved in OPFS</span>}
            {previewMeta.tags.map((tag) => (
              <span key={tag} class="picker-badge">
                {tag}
              </span>
            ))}
          </div>
          <dl class="picker-specs">
            <dt>Maker</dt>
            <dd>{previewMeta.makerLabel}</dd>
            <dt>Download</dt>
            <dd>{formatBytes(previewMeta.downloadBytes)}</dd>
            <dt>Est. memory</dt>
            <dd>{formatBytes(previewCompat.estimatedMemoryBytes)}</dd>
            <dt>Backend</dt>
            <dd>{previewCompat.backendHint}</dd>
            <dt>Storage</dt>
            <dd>
              {isKept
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
          {previewCompat.alternativeId && previewCompat.alternativeName && (
            <p class="picker-preview-alt">
              Lightweight alternative:{" "}
              <button
                type="button"
                class="picker-alt-link"
                onClick={() => onChooseModel(previewCompat.alternativeId ?? "")}
              >
                {previewCompat.alternativeName}
              </button>
            </p>
          )}
        </>
      ) : (
        <p class="picker-preview-note">No model selected.</p>
      )}
    </aside>
  );
}
