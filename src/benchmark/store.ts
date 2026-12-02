// T795.4: Reactive @preact/signals store for the benchmark page.
import { computed, signal } from "@preact/signals";

export const activeSection = signal<string | null>(null);
export const completedSections = signal<number>(0);
export const totalSections = signal<number>(0);
export const reportReady = signal<boolean>(false);

export const completionPercent = computed(() =>
  totalSections.value > 0 ? Math.round((completedSections.value / totalSections.value) * 100) : 0,
);
