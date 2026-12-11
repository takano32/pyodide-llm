// scripts/verify_catalog.ts (T790.1, T1130): validates catalog/models.json against catalog/schema.json,
// enforces semantic invariants (license coverage, shares referential integrity, quantization/size bounds,
// optional family/arch metadata), and asserts exact 1-to-1 parity with src/models.ts.
//
//   node scripts/verify_catalog.ts
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
import {
  DEFAULT_MODEL,
  FORMER_IDS,
  GROUPS,
  LICENSES,
  LICENSE_TEXTS,
  MODELS,
  NOTICES,
} from "../src/models.ts";
import { CATALOG_PATH, stripUndefined } from "./export_catalog.ts";

const root = fileURLToPath(new URL("..", import.meta.url));
export const SCHEMA_PATH = path.join(root, "catalog", "schema.json");

const VALID_DTYPES = new Set(["float32", "float16", "int8", "int6", "ternary", "binary"]);

export type CatalogData = {
  version: number;
  defaultModel: string;
  groups: Record<string, string>;
  formerIds: Record<string, string>;
  licenses: Record<string, string>;
  notices: Record<string, string>;
  licenseTexts: Record<string, string>;
  models: Array<Record<string, unknown>>;
};

export type JsonSchema = {
  $defs?: Record<string, JsonSchema>;
  $ref?: string;
  type?: string;
  const?: unknown;
  enum?: unknown[];
  required?: string[];
  properties?: Record<string, JsonSchema>;
  additionalProperties?: boolean | JsonSchema;
  unevaluatedProperties?: boolean;
  items?: boolean | JsonSchema;
  prefixItems?: JsonSchema[];
  minItems?: number;
  maxItems?: number;
  minLength?: number;
  minimum?: number;
  exclusiveMinimum?: number;
  maximum?: number;
  maxProperties?: number;
  allOf?: JsonSchema[];
  oneOf?: JsonSchema[];
};

type ValidationResult = {
  errors: string[];
  evaluatedProps: Set<string>;
};

function isRecord(value: unknown): value is Record<string, unknown> {
  return value !== null && typeof value === "object" && !Array.isArray(value);
}

function resolveRef(rootSchema: JsonSchema, ref: string): JsonSchema {
  if (!ref.startsWith("#/$defs/")) {
    throw new Error(`Unsupported $ref in schema: ${ref}`);
  }
  const key = ref.slice("#/$defs/".length);
  const target = rootSchema.$defs?.[key];
  if (!target) {
    throw new Error(`Unresolved $ref in schema: ${ref}`);
  }
  return target;
}

export function validateAgainstSchema(
  rootSchema: JsonSchema,
  schema: JsonSchema,
  value: unknown,
  pointer = "$",
): ValidationResult {
  if (schema.$ref) {
    return validateAgainstSchema(rootSchema, resolveRef(rootSchema, schema.$ref), value, pointer);
  }

  const errors: string[] = [];
  const evaluatedProps = new Set<string>();

  if (schema.type !== undefined) {
    const ok =
      (schema.type === "object" && isRecord(value)) ||
      (schema.type === "array" && Array.isArray(value)) ||
      (schema.type === "string" && typeof value === "string") ||
      (schema.type === "boolean" && typeof value === "boolean") ||
      (schema.type === "number" && typeof value === "number" && Number.isFinite(value)) ||
      (schema.type === "integer" && typeof value === "number" && Number.isInteger(value)) ||
      (schema.type === "null" && value === null);
    if (!ok) {
      errors.push(`${pointer}: expected type ${schema.type}, got ${value === null ? "null" : Array.isArray(value) ? "array" : typeof value}`);
      return { errors, evaluatedProps };
    }
  }

  if ("const" in schema && value !== schema.const) {
    errors.push(`${pointer}: expected const ${JSON.stringify(schema.const)}, got ${JSON.stringify(value)}`);
  }

  if (schema.enum && !schema.enum.includes(value)) {
    errors.push(`${pointer}: expected one of ${JSON.stringify(schema.enum)}, got ${JSON.stringify(value)}`);
  }

  if (typeof value === "string" && schema.minLength !== undefined && value.length < schema.minLength) {
    errors.push(`${pointer}: string length ${value.length} < minLength ${schema.minLength}`);
  }

  if (typeof value === "number") {
    if (schema.minimum !== undefined && value < schema.minimum) {
      errors.push(`${pointer}: ${value} < minimum ${schema.minimum}`);
    }
    if (schema.exclusiveMinimum !== undefined && value <= schema.exclusiveMinimum) {
      errors.push(`${pointer}: ${value} <= exclusiveMinimum ${schema.exclusiveMinimum}`);
    }
    if (schema.maximum !== undefined && value > schema.maximum) {
      errors.push(`${pointer}: ${value} > maximum ${schema.maximum}`);
    }
  }

  if (Array.isArray(value)) {
    if (schema.minItems !== undefined && value.length < schema.minItems) {
      errors.push(`${pointer}: array length ${value.length} < minItems ${schema.minItems}`);
    }
    if (schema.maxItems !== undefined && value.length > schema.maxItems) {
      errors.push(`${pointer}: array length ${value.length} > maxItems ${schema.maxItems}`);
    }
    let prefixLen = 0;
    if (schema.prefixItems) {
      prefixLen = schema.prefixItems.length;
      for (let i = 0; i < Math.min(value.length, prefixLen); i += 1) {
        const sub = validateAgainstSchema(rootSchema, schema.prefixItems[i], value[i], `${pointer}[${i}]`);
        errors.push(...sub.errors);
      }
    }
    if (schema.items !== undefined) {
      for (let i = prefixLen; i < value.length; i += 1) {
        if (schema.items === false) {
          errors.push(`${pointer}[${i}]: additional tuple item not allowed`);
        } else if (schema.items !== true) {
          const sub = validateAgainstSchema(rootSchema, schema.items, value[i], `${pointer}[${i}]`);
          errors.push(...sub.errors);
        }
      }
    }
  }

  if (isRecord(value)) {
    const keys = Object.keys(value);
    if (schema.maxProperties !== undefined && keys.length > schema.maxProperties) {
      errors.push(`${pointer}: object has ${keys.length} properties > maxProperties ${schema.maxProperties}`);
    }
    if (schema.required) {
      for (const req of schema.required) {
        if (!(req in value)) {
          errors.push(`${pointer}: missing required property "${req}"`);
        }
      }
    }
    if (schema.properties) {
      for (const [prop, propSchema] of Object.entries(schema.properties)) {
        if (prop in value) {
          evaluatedProps.add(prop);
          const sub = validateAgainstSchema(rootSchema, propSchema, value[prop], `${pointer}.${prop}`);
          errors.push(...sub.errors);
        }
      }
    }
    if (schema.additionalProperties !== undefined) {
      for (const key of keys) {
        if (schema.properties && key in schema.properties) continue;
        if (schema.additionalProperties === false) {
          errors.push(`${pointer}.${key}: additional property not allowed`);
        } else if (schema.additionalProperties !== true) {
          evaluatedProps.add(key);
          const sub = validateAgainstSchema(rootSchema, schema.additionalProperties, value[key], `${pointer}.${key}`);
          errors.push(...sub.errors);
        }
      }
    }
  }

  if (schema.allOf) {
    for (const branch of schema.allOf) {
      const sub = validateAgainstSchema(rootSchema, branch, value, pointer);
      errors.push(...sub.errors);
      for (const prop of sub.evaluatedProps) evaluatedProps.add(prop);
    }
  }

  if (schema.oneOf) {
    const passing: ValidationResult[] = [];
    for (const branch of schema.oneOf) {
      const sub = validateAgainstSchema(rootSchema, branch, value, pointer);
      if (sub.errors.length === 0) passing.push(sub);
    }
    if (passing.length !== 1) {
      errors.push(`${pointer}: expected exactly 1 oneOf branch to match, matched ${passing.length}`);
    } else {
      for (const prop of passing[0].evaluatedProps) evaluatedProps.add(prop);
    }
  }

  if (schema.unevaluatedProperties === false && isRecord(value)) {
    for (const key of Object.keys(value)) {
      if (!evaluatedProps.has(key)) {
        errors.push(`${pointer}.${key}: unevaluated property not allowed`);
      }
    }
  }

  return { errors, evaluatedProps };
}

function checkPositiveSize(
  errors: string[],
  modelId: string,
  field: string,
  value: unknown,
): void {
  if (value === undefined) return;
  if (typeof value !== "number" || !Number.isFinite(value) || value <= 0) {
    errors.push(`${modelId}.${field}: expected positive finite number, got ${JSON.stringify(value)}`);
  }
}

function checkLicenseRepo(
  errors: string[],
  licenses: Record<string, string>,
  modelId: string,
  field: string,
  repo: unknown,
): void {
  if (typeof repo !== "string" || repo.length === 0) return;
  const license = licenses[repo];
  if (typeof license !== "string" || license.trim().length === 0) {
    errors.push(`${modelId}.${field}: repo "${repo}" missing from catalog.licenses`);
  }
}

export function validateCatalogSemantics(catalog: CatalogData): string[] {
  const errors: string[] = [];
  const idSet = new Set<string>();

  for (const entry of catalog.models) {
    const id = String(entry.id);
    if (idSet.has(id)) {
      errors.push(`duplicate model id "${id}"`);
    }
    idSet.add(id);
  }

  if (!idSet.has(catalog.defaultModel)) {
    errors.push(`defaultModel "${catalog.defaultModel}" not found in catalog.models`);
  }
  for (const [oldId, targetId] of Object.entries(catalog.formerIds)) {
    if (!idSet.has(targetId)) {
      errors.push(`formerIds["${oldId}"] -> "${targetId}" not found in catalog.models`);
    }
  }

  for (const entry of catalog.models) {
    const id = String(entry.id);

    // Optional family / arch metadata must be non-empty trimmed strings when present
    for (const metaKey of ["family", "arch"]) {
      if (metaKey in entry) {
        const val = entry[metaKey];
        if (typeof val !== "string" || val.trim().length === 0) {
          errors.push(`${id}.${metaKey}: must be a non-empty string`);
        }
      }
    }

    // License coverage for all referenced repositories
    checkLicenseRepo(errors, catalog.licenses, id, "source", entry.source);
    checkLicenseRepo(errors, catalog.licenses, id, "original", entry.original);
    if (isRecord(entry.hf)) {
      checkLicenseRepo(errors, catalog.licenses, id, "hf.repo", entry.hf.repo);
      if (isRecord(entry.hf.vocabulary)) {
        checkLicenseRepo(errors, catalog.licenses, id, "hf.vocabulary.repo", entry.hf.vocabulary.repo);
      }
      if (isRecord(entry.hf.mmproj)) {
        checkLicenseRepo(errors, catalog.licenses, id, "hf.mmproj.repo", entry.hf.mmproj.repo);
        checkPositiveSize(errors, id, "hf.mmproj.bytes", entry.hf.mmproj.bytes);
      }
    }

    // shares referential integrity (must be a group of existing model ids including itself)
    if (Array.isArray(entry.shares)) {
      const seen = new Set<string>();
      for (const target of entry.shares) {
        if (typeof target !== "string" || !idSet.has(target)) {
          errors.push(`${id}.shares: target "${String(target)}" not found in catalog.models`);
        } else if (seen.has(target)) {
          errors.push(`${id}.shares: duplicate target "${target}"`);
        } else {
          seen.add(target);
        }
      }
      if (entry.shares.length < 2) {
        errors.push(`${id}.shares: shared group must contain at least 2 model ids`);
      }
    }

    // Quantization dtype & size consistency
    for (const sizeKey of ["bytes", "download", "converted", "loaded", "table", "needs"]) {
      checkPositiveSize(errors, id, sizeKey, entry[sizeKey]);
    }
    if (isRecord(entry.translation) && isRecord(entry.translation.shortlist)) {
      checkPositiveSize(errors, id, "translation.shortlist.bytes", entry.translation.shortlist.bytes);
    }
    if (isRecord(entry.options) && entry.options.dtype !== undefined) {
      if (typeof entry.options.dtype !== "string" || !VALID_DTYPES.has(entry.options.dtype)) {
        errors.push(`${id}.options.dtype: unsupported dtype ${JSON.stringify(entry.options.dtype)}`);
      }
    }
    if (isRecord(entry.conversion) && entry.conversion.dtype !== undefined) {
      if (typeof entry.conversion.dtype !== "string" || !VALID_DTYPES.has(entry.conversion.dtype)) {
        errors.push(`${id}.conversion.dtype: unsupported dtype ${JSON.stringify(entry.conversion.dtype)}`);
      }
    }
  }

  return errors;
}

export function verifyCatalog(catalogPath = CATALOG_PATH, schemaPath = SCHEMA_PATH) {
  const schema = JSON.parse(fs.readFileSync(schemaPath, "utf8")) as JsonSchema;
  const catalog = JSON.parse(fs.readFileSync(catalogPath, "utf8")) as CatalogData;

  // 1. JSON Schema validation
  const validation = validateAgainstSchema(schema, schema, catalog);
  assert.deepEqual(
    validation.errors,
    [],
    `catalog/models.json failed schema validation:\n${validation.errors.slice(0, 20).join("\n")}`,
  );

  // 2. Semantic integrity (ids, formerIds, licenses, shares, quantization/size, family/arch)
  const semanticErrors = validateCatalogSemantics(catalog);
  assert.deepEqual(
    semanticErrors,
    [],
    `catalog/models.json failed semantic validation:\n${semanticErrors.slice(0, 20).join("\n")}`,
  );

  // 3. Exact 1-to-1 parity with src/models.ts exports
  const expectedModels = stripUndefined(MODELS);
  assert.equal(
    catalog.models.length,
    expectedModels.length,
    `model count mismatch: catalog has ${catalog.models.length}, src/models.ts has ${expectedModels.length}`,
  );
  for (let i = 0; i < expectedModels.length; i += 1) {
    assert.deepStrictEqual(
      catalog.models[i],
      expectedModels[i],
      `1-to-1 mismatch at models[${i}] (${expectedModels[i].id})`,
    );
  }
  assert.deepStrictEqual(catalog.groups, stripUndefined(GROUPS), "groups mismatch with GROUPS");
  assert.deepStrictEqual(catalog.licenses, stripUndefined(LICENSES), "licenses mismatch with LICENSES");
  assert.deepStrictEqual(catalog.notices, stripUndefined(NOTICES), "notices mismatch with NOTICES");
  assert.deepStrictEqual(catalog.licenseTexts, stripUndefined(LICENSE_TEXTS), "licenseTexts mismatch with LICENSE_TEXTS");
  assert.equal(catalog.defaultModel, DEFAULT_MODEL.id, "defaultModel mismatch with DEFAULT_MODEL.id");
  assert.deepStrictEqual(catalog.formerIds, stripUndefined(FORMER_IDS), "formerIds mismatch with FORMER_IDS");

  return {
    totalModels: catalog.models.length,
    licenses: Object.keys(catalog.licenses).length,
    groups: Object.keys(catalog.groups).length,
  };
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  const result = verifyCatalog();
  console.log(
    `verify_catalog: ok (${result.totalModels} models, ${result.groups} groups, ${result.licenses} licenses; schema + semantics valid + 1-to-1 parity with src/models.ts)`,
  );
}
