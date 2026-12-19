// src/page/components/model-picker-keyboard.ts (T3163.2.2): Focus trap and roving keyboard
// navigation helpers extracted from ModelPicker.tsx.
import type { PickerModelMeta } from "../../models/picker-meta.ts";

const FOCUSABLE_SELECTOR =
  'button:not([disabled]), input:not([disabled]), select:not([disabled]), a[href], [tabindex]:not([tabindex="-1"])';

export function trapModalFocus(modal: HTMLDivElement | null, event: KeyboardEvent): boolean {
  if (!modal) return false;
  const focusables = [...modal.querySelectorAll<HTMLElement>(FOCUSABLE_SELECTOR)].filter((el) => el.offsetParent !== null);
  if (focusables.length === 0) return false;
  const first = focusables[0];
  const last = focusables[focusables.length - 1];
  if (event.shiftKey && (document.activeElement === first || document.activeElement === modal)) {
    event.preventDefault();
    last.focus();
    return true;
  }
  if (!event.shiftKey && document.activeElement === last) {
    event.preventDefault();
    first.focus();
    return true;
  }
  return false;
}

export function moveChipGroupFocus(target: EventTarget | null, step: 1 | -1, event: KeyboardEvent): boolean {
  if (!(target instanceof HTMLButtonElement)) return false;
  const group = target.closest(".picker-filter-chips, .picker-shelf-chips");
  if (!group) return false;
  const items = [...group.querySelectorAll<HTMLButtonElement>("button:not([disabled])")];
  const idx = items.indexOf(target);
  if (idx < 0 || items.length <= 1) return false;
  event.preventDefault();
  items[(idx + step + items.length) % items.length].focus();
  return true;
}

export function stepVisibleModelFocus(
  visibleOrder: readonly PickerModelMeta[],
  currentId: string | undefined,
  step: 1 | -1,
  focusModel: (id: string, scrollIntoView?: boolean) => void,
  event: KeyboardEvent,
): boolean {
  if (visibleOrder.length === 0) return false;
  event.preventDefault();
  const idx = visibleOrder.findIndex((m) => m.id === currentId);
  const next = visibleOrder[idx < 0 ? 0 : (idx + step + visibleOrder.length) % visibleOrder.length];
  if (next) focusModel(next.id, true);
  return true;
}

export function jumpVisibleModelEdge(
  visibleOrder: readonly PickerModelMeta[],
  target: EventTarget | null,
  listEl: HTMLDivElement | null,
  toEnd: boolean,
  focusModel: (id: string, scrollIntoView?: boolean) => void,
  event: KeyboardEvent,
): boolean {
  if (!(target instanceof HTMLElement) || !listEl?.contains(target) || visibleOrder.length === 0) return false;
  event.preventDefault();
  const item = toEnd ? visibleOrder[visibleOrder.length - 1] : visibleOrder[0];
  if (item) focusModel(item.id, true);
  return true;
}

export function activatePickerEnter(
  target: EventTarget | null,
  searchEl: HTMLInputElement | null,
  previewId: string | undefined,
  chooseModel: (id: string) => void,
  event: KeyboardEvent,
): void {
  const el = target instanceof HTMLElement ? target : null;
  if (el === searchEl && previewId) {
    event.preventDefault();
    chooseModel(previewId);
  } else if (el && (el.classList.contains("picker-variant") || el.classList.contains("picker-shelf-chip")) && el.dataset.modelId) {
    event.preventDefault();
    chooseModel(el.dataset.modelId);
  }
}
