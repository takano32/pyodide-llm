// src/page/components/ModelPicker.tsx (T800.2-T800.4): Command Palette model picker with
// shortcut shelves (OPFS saved, pinned/recent, recommended), facet filters, 2-stage
// collapsible family cards, and pre-selection spec preview card.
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
import { activeModelId, isGenerating, keptModelIds } from "../store.ts";

const TAG_LABELS: readonly { readonly tag: PickerTag; readonly label: string }[] = [
  { tag: "japanese", label: "Japanese" },
  { tag: "thinking", label: "Thinking" },
  { tag: "vision", label: "Vision" },
  { tag: "translation", label: "Translation" },
  { tag: "judge", label: "Judge" },
  { tag: "site", label: "Built-in" },
];

const SIZE_LABELS: readonly { readonly band: SizeBand; readonly label: string }[] = [
  { band: "tiny", label: "< 100 MB" },
  { band: "small", label: "100-500 MB" },
  { band: "medium", label: "0.5-2 GB" },
  { band: "large", label: "2 GB+" },
];

const META_BY_ID = new Map<string, PickerModelMeta>(PICKER_MODELS.map((m) => [m.id, m]));
const RECOMMENDED_MODELS = PICKER_MODELS.filter((m) => m.recommended !== undefined);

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
  const [expandedFamilies, setExpandedFamilies] = useState<ReadonlySet<string>>(() => new Set());
  const [recentIds, setRecentIds] = useState<readonly string[]>(() => loadRecentModels(storage));
  const [pinnedIds, setPinnedIds] = useState<readonly string[]>(() => loadPinnedModels(storage));
  const searchRef = useRef<HTMLInputElement>(null);

  const keptIds = keptModelIds.value;
  const disabled = isGenerating.value || selectEl.disabled;
  const signalActiveId = activeModelId.value;
  const effectiveSelectedId = signalActiveId || selectedId;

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
      if ((event.metaKey || event.ctrlKey) && event.key.toLowerCase() === "k") {
        event.preventDefault();
        if (!disabled) setOpen((prev) => !prev);
      } else if (event.key === "Escape" && open) {
        event.preventDefault();
        setOpen(false);
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [open, disabled]);

  useEffect(() => {
    if (open) {
      setFocusedId(effectiveSelectedId);
      requestAnimationFrame(() => searchRef.current?.focus());
    }
  }, [open, effectiveSelectedId]);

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

  const families = useMemo(() => groupByFamily(filtered), [filtered]);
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

  const previewMeta = META_BY_ID.get(focusedId) ?? filtered[0] ?? META_BY_ID.get(DEFAULT_MODEL.id);
  const previewCompat = previewMeta ? assessCompatibility(previewMeta.entry, env) : undefined;

  const chooseModel = (id: string) => {
    if (selectEl.disabled) return;
    selectEl.value = id;
    selectEl.dispatchEvent(new Event("change", { bubbles: true }));
    setSelectedId(id);
    setRecentIds(recordRecentModel(id, storage));
    setOpen(false);
  };

  const openOtherRepository = () => {
    if (selectEl.disabled) return;
    setOpen(false);
    selectEl.value = OTHER;
    selectEl.dispatchEvent(new Event("change", { bubbles: true }));
  };

  const toggleTag = (tag: PickerTag) => {
    setTags((prev) => (prev.includes(tag) ? prev.filter((item) => item !== tag) : [...prev, tag]));
  };

  const toggleSize = (band: SizeBand) => {
    setSizeBands((prev) => (prev.includes(band) ? prev.filter((item) => item !== band) : [...prev, band]));
  };

  const toggleFamily = (familyId: string) => {
    setExpandedFamilies((prev) => {
      const next = new Set(prev);
      if (next.has(familyId)) next.delete(familyId);
      else next.add(familyId);
      return next;
    });
  };

  const togglePin = (id: string) => {
    setPinnedIds(togglePinnedModel(id, storage));
  };

  const triggerLabel = currentLabelFor(selectEl, effectiveSelectedId);
  const isSearching = query.trim().length > 0 || tags.length > 0 || sizeBands.length > 0 || keptOnly;

  return (
    <>
      <button
        type="button"
        id="model-picker-trigger"
        class="picker-trigger"
        disabled={disabled}
        aria-haspopup="dialog"
        aria-expanded={open}
        onClick={() => setOpen(true)}
      >
        <span class="picker-trigger-name">{triggerLabel}</span>
        <kbd class="picker-trigger-kbd">⌘K</kbd>
      </button>

      {open && (
        <div
          class="picker-backdrop"
          role="dialog"
          aria-modal="true"
          aria-label="Choose a model"
          onClick={(event) => {
            if (event.target === event.currentTarget) setOpen(false);
          }}
        >
          <div class="picker-modal">
            <div class="picker-header">
              <input
                ref={searchRef}
                type="search"
                class="picker-search"
                value={query}
                placeholder={`Search ${PICKER_MODELS.length} models by name, family, language, or license...`}
                aria-label="Search models"
                onInput={(event) => setQuery(event.currentTarget.value)}
              />
              <button type="button" class="picker-close" onClick={() => setOpen(false)}>
                Close
              </button>
            </div>

            <div class="picker-shelves">
              {keptShelf.length > 0 && (
                <div class="picker-shelf-row">
                  <span class="picker-shelf-label">Saved (OPFS)</span>
                  {keptShelf.slice(0, 8).map((item) => (
                    <button
                      key={item.id}
                      type="button"
                      class="picker-shelf-chip"
                      data-active={String(item.id === effectiveSelectedId)}
                      onClick={() => setFocusedId(item.id)}
                      onDblClick={() => chooseModel(item.id)}
                    >
                      {item.name}
                    </button>
                  ))}
                </div>
              )}

              {pinnedAndRecent.length > 0 && (
                <div class="picker-shelf-row">
                  <span class="picker-shelf-label">Pinned / Recent</span>
                  {pinnedAndRecent.slice(0, 8).map((item) => (
                    <button
                      key={item.id}
                      type="button"
                      class="picker-shelf-chip"
                      data-active={String(item.id === effectiveSelectedId)}
                      onClick={() => setFocusedId(item.id)}
                      onDblClick={() => chooseModel(item.id)}
                    >
                      {pinnedIds.includes(item.id) ? "★ " : ""}
                      {item.name}
                    </button>
                  ))}
                </div>
              )}

              <div class="picker-shelf-row">
                <span class="picker-shelf-label">Recommended</span>
                {RECOMMENDED_MODELS.map((item) => (
                  <button
                    key={item.id}
                    type="button"
                    class="picker-shelf-chip"
                    data-active={String(item.id === effectiveSelectedId)}
                    onClick={() => setFocusedId(item.id)}
                    onDblClick={() => chooseModel(item.id)}
                  >
                    {item.name}
                  </button>
                ))}
              </div>
            </div>

            <div class="picker-controls">
              {TAG_LABELS.map(({ tag, label }) => (
                <button
                  key={tag}
                  type="button"
                  class="picker-chip"
                  aria-pressed={tags.includes(tag)}
                  onClick={() => toggleTag(tag)}
                >
                  {label}
                </button>
              ))}
              {SIZE_LABELS.map(({ band, label }) => (
                <button
                  key={band}
                  type="button"
                  class="picker-chip"
                  aria-pressed={sizeBands.includes(band)}
                  onClick={() => toggleSize(band)}
                >
                  {label}
                </button>
              ))}
              {keptIds.size > 0 && (
                <button
                  type="button"
                  class="picker-chip"
                  aria-pressed={keptOnly}
                  onClick={() => setKeptOnly((prev) => !prev)}
                >
                  Saved only ({keptIds.size})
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

            <div class="picker-body">
              <div class="picker-list" role="region" aria-label="Model families">
                {families.length === 0 ? (
                  <p class="picker-preview-note">
                    No models match your filters. Try turning off &ldquo;Works on this device&rdquo; or clearing chips.
                  </p>
                ) : (
                  families.map((family) => {
                    const hasActive = family.models.some((m) => m.id === effectiveSelectedId || m.id === focusedId);
                    const isExpanded =
                      isSearching || family.models.length === 1 || hasActive || expandedFamilies.has(family.familyId);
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
                          onClick={() => toggleFamily(family.familyId)}
                        >
                          <span>
                            {isExpanded ? "▾ " : "▸ "}
                            {family.familyLabel}
                          </span>
                          <span class="picker-family-meta">
                            {family.models.length} {family.models.length === 1 ? "variant" : "variants"} · {rangeText}
                          </span>
                        </button>
                        {isExpanded && (
                          <div class="picker-variants">
                            {family.models.map((item) => {
                              const compat = assessCompatibility(item.entry, env);
                              const isKept = keptIds.has(item.id);
                              return (
                                <button
                                  key={item.id}
                                  type="button"
                                  class="picker-variant"
                                  data-focused={String(item.id === previewMeta?.id)}
                                  data-selected={String(item.id === effectiveSelectedId)}
                                  onClick={() => setFocusedId(item.id)}
                                  onDblClick={() => chooseModel(item.id)}
                                >
                                  <span>{item.variantLabel}</span>
                                  <span class="picker-variant-badges">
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

              {previewMeta && previewCompat && (
                <aside class="picker-preview" aria-label="Model details">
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
                      onClick={() => togglePin(previewMeta.id)}
                    >
                      {pinnedIds.includes(previewMeta.id) ? "Unpin" : "Pin"}
                    </button>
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
                        <dd>{previewMeta.sourceRepo}</dd>
                      </>
                    )}
                  </dl>
                  <p class="picker-preview-note">{previewCompat.reason}</p>
                </aside>
              )}
            </div>

            <div class="picker-footer">
              <span>
                Showing {filtered.length} of {PICKER_MODELS.length} models in {families.length} families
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
  const host = document.createElement("span");
  host.id = "model-picker-host";
  selectEl.insertAdjacentElement("afterend", host);
  render(<ModelPicker selectEl={selectEl} />, host);
}
