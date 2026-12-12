import { describe, expect, it } from "vitest";
import { PYTHON_TOKENFORMS } from "../../src/runtime/built/facts/tokenforms.ts";
import { GLUS, TOKEN_FORMS, prioritizeTokenForms } from "../../src/runtime/gpu/tokens.ts";

describe("T1072: gpu/tokens.ts & tokenforms.ts Python fact table sync", () => {
  it("TOKEN_FORMS and GLUS stay strictly synchronized with PYTHON_TOKENFORMS", () => {
    expect(TOKEN_FORMS.length).toBe(PYTHON_TOKENFORMS.forms.length);
    for (let i = 0; i < PYTHON_TOKENFORMS.forms.length; i++) {
      const py = PYTHON_TOKENFORMS.forms[i];
      const ts = TOKEN_FORMS[i];
      expect(ts.name).toBe(py.name);
      expect(ts.dp4a).toBe(py.dp4a);
      expect(ts.subgroups).toBe(py.subgroups);
      expect(Boolean(ts.normApart)).toBe(py.normApart);
    }
    expect(GLUS).toEqual(PYTHON_TOKENFORMS.glus);
  });

  it("prioritizeTokenForms handles forceTokens, remembered hoisting, and default order", () => {
    const def = prioritizeTokenForms(TOKEN_FORMS, null, null);
    expect(def.kept).toBeUndefined();
    expect(def.forms.map((f) => f.name)).toEqual(TOKEN_FORMS.map((f) => f.name));

    const forced = prioritizeTokenForms(TOKEN_FORMS, "DP4A, fused (T175)", "llama.cpp, fused (T150)");
    expect(forced.kept).toBeUndefined();
    expect(forced.forms.map((f) => f.name)).toEqual(["DP4A, fused (T175)"]);

    const remembered = prioritizeTokenForms(TOKEN_FORMS, null, "DP4A, fused (T175), the norms apart");
    expect(remembered.kept?.name).toBe("DP4A, fused (T175), the norms apart");
    expect(remembered.forms[0]?.name).toBe("DP4A, fused (T175), the norms apart");
    expect(remembered.forms.length).toBe(TOKEN_FORMS.length);

    const missingRemembered = prioritizeTokenForms(TOKEN_FORMS, null, "nonexistent form");
    expect(missingRemembered.kept).toBeUndefined();
    expect(missingRemembered.forms.map((f) => f.name)).toEqual(TOKEN_FORMS.map((f) => f.name));
  });
});
