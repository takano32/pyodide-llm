// T1258: Verify PDF Vision vs RAG auto-detection, lightweight text extraction, and manual override UI routing.

import { describe, expect, it } from "vitest";
import {
  decidePdfIngestMode,
  extractPdfPlainText,
  isPdfFile,
} from "../../src/page/rag-panel.ts";

function bytesOf(text: string): Uint8Array {
  return new TextEncoder().encode(text);
}

describe("PDF attachment Vision vs RAG auto-detection & selection (T1258)", () => {
  it("detects PDF files by MIME type or .pdf extension", () => {
    expect(isPdfFile({ name: "scan.pdf", type: "" })).toBe(true);
    expect(isPdfFile({ name: "report.PDF", type: "application/octet-stream" })).toBe(true);
    expect(isPdfFile({ name: "blob", type: "application/pdf" })).toBe(true);
    expect(isPdfFile({ name: "notes.md", type: "text/markdown" })).toBe(false);
  });

  it("extracts text streams from text PDFs and routes to RAG", () => {
    const textPdf = [
      "%PDF-1.4",
      "1 0 obj << /Type /Page >> endobj",
      "2 0 obj << /Length 80 >> stream",
      "BT (Pyodide LLM WebGPU inference architecture overview and latency notes) Tj ET",
      "endstream endobj",
    ].join("\n");

    const extracted = extractPdfPlainText(bytesOf(textPdf));
    expect(extracted.pageCount).toBe(1);
    expect(extracted.text).toContain("Pyodide LLM WebGPU");

    const decision = decidePdfIngestMode(extracted.text, extracted.pageCount, {
      preferredMode: "auto",
      hasVisionModel: true,
    });
    expect(decision.isScanned).toBe(false);
    expect(decision.selectedMode).toBe("rag");
    expect(decision.recommendedMode).toBe("rag");
  });

  it("detects scanned image-only PDFs and rescues them via Vision routing guidance", () => {
    const scannedPdf = [
      "%PDF-1.4",
      "1 0 obj << /Type /Page >> endobj",
      "2 0 obj << /Type /Page >> endobj",
      "3 0 obj << /Subtype /Image /Width 1200 /Height 1600 >> stream\n\x00\xff\xd8\xff\nendstream endobj",
    ].join("\n");

    const extracted = extractPdfPlainText(bytesOf(scannedPdf));
    expect(extracted.pageCount).toBe(2);
    expect(extracted.text).toBe("");

    const withVision = decidePdfIngestMode(extracted.text, extracted.pageCount, {
      preferredMode: "auto",
      hasVisionModel: true,
    });
    expect(withVision.isScanned).toBe(true);
    expect(withVision.selectedMode).toBe("vision");
    expect(withVision.needsVisionModel).toBe(false);
    expect(withVision.message).toContain("Scanned PDF detected");

    const withoutVision = decidePdfIngestMode(extracted.text, extracted.pageCount, {
      preferredMode: "auto",
      hasVisionModel: false,
    });
    expect(withoutVision.selectedMode).toBe("vision");
    expect(withoutVision.needsVisionModel).toBe(true);
    expect(withoutVision.message).toContain("Vision-capable model");
  });

  it("respects manual RAG and Vision mode overrides", () => {
    const manualRag = decidePdfIngestMode("", 1, { preferredMode: "rag", hasVisionModel: true });
    expect(manualRag.selectedMode).toBe("rag");
    expect(manualRag.recommendedMode).toBe("vision");
    expect(manualRag.message).toContain("likely scanned");

    const manualVision = decidePdfIngestMode("A".repeat(120), 1, {
      preferredMode: "vision",
      hasVisionModel: true,
    });
    expect(manualVision.selectedMode).toBe("vision");
    expect(manualVision.isScanned).toBe(false);
  });
});
