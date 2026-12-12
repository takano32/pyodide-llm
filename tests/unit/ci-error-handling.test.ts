import { describe, expect, it } from "vitest";
import { classifyGhError, extractFailureSummary, parseJsonSafe, validateMinutes } from "../checks/ci-runs.ts";

describe("T1404 ci.ts error handling helpers", () => {
  it("classifies rate limit, auth, missing binary, 404, client, and transient errors", () => {
    expect(classifyGhError("gh: API rate limit exceeded (HTTP 429)")).toMatchObject({ kind: "rate_limit", retryable: true });
    expect(classifyGhError("To get started with GitHub CLI, please run: gh auth login (HTTP 401)")).toMatchObject({ kind: "auth", retryable: false });
    expect(classifyGhError("spawn gh ENOENT")).toMatchObject({ kind: "missing_binary", retryable: false });
    expect(classifyGhError("gh: Not Found (HTTP 404)")).toMatchObject({ kind: "not_found", retryable: false });
    expect(classifyGhError("gh: Workflow does not have 'workflow_dispatch' trigger (HTTP 422)")).toMatchObject({ kind: "client_error", retryable: false });
    expect(classifyGhError("HTTP 502 Bad Gateway")).toMatchObject({ kind: "transient", retryable: true });
  });

  it("validates --minutes and parses JSON safely with context", () => {
    expect(validateMinutes("30")).toBe(30);
    expect(() => validateMinutes("0")).toThrow(/positive number/);
    expect(() => validateMinutes("abc")).toThrow(/positive number/);
    expect(parseJsonSafe<{ id: number }>('{"id": 42}', "runs/42")).toEqual({ id: 42 });
    expect(() => parseJsonSafe("<html>502</html>", "runs/42")).toThrow(/invalid JSON from runs\/42/);
  });

  it("extracts failure summary lines with ##[error] and fallback patterns", () => {
    const withAnnotation = [
      "2026-12-12T00:00:01.000Z ##[group]Run npm test",
      "2026-12-12T00:00:02.000Z running suite",
      "2026-12-12T00:00:03.000Z ##[error]Process completed with exit code 1.",
    ].join("\n");
    expect(extractFailureSummary(withAnnotation)).toEqual([
      "running suite",
      "##[error]Process completed with exit code 1.",
    ]);

    const withoutAnnotation = [
      "2026-12-12T00:00:01.000Z ##[group]Run pytest",
      "2026-12-12T00:00:02.000Z tests/unit/test_a.py::test_x",
      "2026-12-12T00:00:03.000Z FAILED tests/unit/test_a.py::test_x",
      "2026-12-12T00:00:04.000Z trailing noise",
    ].join("\n");
    expect(extractFailureSummary(withoutAnnotation)).toEqual([
      "tests/unit/test_a.py::test_x",
      "FAILED tests/unit/test_a.py::test_x",
    ]);
  });
});
