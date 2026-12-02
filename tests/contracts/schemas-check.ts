import assert from "node:assert/strict";
import {
  DtypeSchema,
  HfConfigSchema,
  HfRepoTreeSchema,
  KeptManifestSchema,
  RememberedModelSchema,
  SampledSettingsSchema,
  parseJson,
  parseValue,
} from "../../src/runtime/schemas.ts";

assert.equal(parseValue(DtypeSchema, "int8"), "int8");
assert.equal(parseValue(DtypeSchema, "unknown"), undefined);

const cfg = parseValue(HfConfigSchema, { model_type: "llama", hidden_size: 256, num_hidden_layers: 4 });
assert.equal(cfg?.model_type, "llama");
assert.equal(parseValue(HfConfigSchema, null), undefined);

const tree = parseValue(HfRepoTreeSchema, [{ type: "file", path: "config.json", size: 123 }]);
assert.equal(tree?.length, 1);
assert.equal(parseValue(HfRepoTreeSchema, "not-an-array"), undefined);

assert.equal(parseJson(KeptManifestSchema, "invalid-json{"), undefined);
assert.equal(parseValue(SampledSettingsSchema, "bad"), undefined);
assert.equal(parseValue(RememberedModelSchema, "bad"), undefined);

console.log("schemas-check: ok (Valibot external boundary schemas verified)");
