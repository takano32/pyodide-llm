// T795.3/T800.2: Reactive @preact/signals store for the chat page.
import { signal } from "@preact/signals";

export const activeModelId = signal<string>("");
export const activeModelName = signal<string>("");
export const isGenerating = signal<boolean>(false);
export const streamedTokens = signal<number>(0);
export const keptModelIds = signal<ReadonlySet<string>>(new Set());
export const isOffline = signal<boolean>(typeof navigator !== "undefined" && navigator.onLine === false);
