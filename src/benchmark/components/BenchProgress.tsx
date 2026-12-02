// T795.4: Lightweight Preact + Signals progress badge for /benchmark/.
import { render } from "preact";
import { activeSection, completionPercent, totalSections } from "../store.ts";

export function BenchProgress() {
  if (totalSections.value === 0) return null;
  return (
    <span class="bench-signal-badge" aria-live="off">
      {activeSection.value ? `${activeSection.value} (${completionPercent.value}%)` : `${completionPercent.value}%`}
    </span>
  );
}

export function mountBenchProgress(container: HTMLElement | null) {
  if (!container) return;
  const host = document.createElement("span");
  host.id = "bench-signal-host";
  container.append(host);
  render(<BenchProgress />, host);
}
