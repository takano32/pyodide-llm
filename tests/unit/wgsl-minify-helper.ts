// tests/unit/wgsl-minify-helper.ts (T3155.2.3): TypeScript mirror of scripts/build_wgsl.py:minify_wgsl
// for WGSL bundle parity tests against source .wgsl files on disk.

export function minifyWgsl(source: string): string {
  const text = source.replace(/\r\n/g, "\n").replace(/\r/g, "\n");
  const out: string[] = [];
  let i = 0;
  const n = text.length;
  while (i < n) {
    const ch = text[i];
    if (ch === "/" && i + 1 < n) {
      const nxt = text[i + 1];
      if (nxt === "/") {
        i += 2;
        while (i < n && text[i] !== "\n") {
          i++;
        }
        continue;
      }
      if (nxt === "*") {
        let depth = 1;
        let hasNewline = false;
        i += 2;
        while (i < n && depth > 0) {
          if (text[i] === "/" && i + 1 < n && text[i + 1] === "*") {
            depth++;
            i += 2;
          } else if (text[i] === "*" && i + 1 < n && text[i + 1] === "/") {
            depth--;
            i += 2;
          } else {
            if (text[i] === "\n") {
              hasNewline = true;
            }
            i++;
          }
        }
        out.push(hasNewline ? "\n" : " ");
        continue;
      }
    }
    out.push(ch);
    i++;
  }

  const lines: string[] = [];
  for (const rawLine of out.join("").split("\n")) {
    const collapsed = rawLine.replace(/[ \t]+/g, " ").trim();
    if (collapsed.length > 0) {
      lines.push(collapsed);
    }
  }
  return lines.join("\n");
}
