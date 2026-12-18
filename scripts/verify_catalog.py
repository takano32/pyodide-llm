#!/usr/bin/env python3
"""scripts/verify_catalog.py (T968.1, T1414, T1492): Python SSOT catalog schema & semantic verifier.

Validates `catalog/models.json` against `catalog/schema.json` and enforces all semantic
invariants (unique model IDs, `defaultModel`, `formerIds`, license coverage for all referenced
repos, `shares` referential integrity, quantization dtype allowlist, positive finite sizes,
and optional `family`/`arch` non-empty strings).
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path
from typing import Any, TypeGuard

ROOT = Path(__file__).resolve().parent.parent
CATALOG_PATH = ROOT / "catalog" / "models.json"
SCHEMA_PATH = ROOT / "catalog" / "schema.json"

VALID_DTYPES = frozenset({"int8", "int6", "int4", "ternary", "float16", "float32", "mxfp4"})
VALID_TASKS = frozenset(
    {"text-generation", "vision", "audio", "embedding", "reranking", "seq2seq", "translation", "tts"}
)
PINNED_REV_RE = re.compile(r"^[0-9a-f]{40}$")
PLACEHOLDER_VALUES = frozenset({"tbd", "todo", "unknown", "none"})


def _is_record(value: Any) -> TypeGuard[dict[str, Any]]:
    return isinstance(value, dict)


def _resolve_ref(root_schema: dict[str, Any], ref: str) -> dict[str, Any]:
    if not ref.startswith("#/"):
        raise ValueError(f"Unsupported $ref: {ref}")
    cur: Any = root_schema
    for part in ref[2:].split("/"):
        if not isinstance(cur, dict) or part not in cur:
            raise ValueError(f"Unresolved $ref: {ref}")
        cur = cur[part]
    if not isinstance(cur, dict):
        raise ValueError(f"$ref did not resolve to schema object: {ref}")
    return cur


def _type_matches(expected: str, value: Any) -> bool:
    if expected == "object":
        return isinstance(value, dict)
    if expected == "array":
        return isinstance(value, list)
    if expected == "string":
        return isinstance(value, str)
    if expected == "boolean":
        return isinstance(value, bool)
    if expected == "null":
        return value is None
    if expected == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if expected == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
    return True


def validate_against_schema(
    root_schema: dict[str, Any],
    schema: dict[str, Any],
    value: Any,
    pointer: str = "$",
) -> tuple[list[str], set[str]]:
    """Validate `value` against a Draft 2020-12 subset JSON Schema (`$ref`, `oneOf`, `allOf`, `unevaluatedProperties`)."""
    errors: list[str] = []
    evaluated_props: set[str] = set()

    if "$ref" in schema:
        resolved = _resolve_ref(root_schema, schema["$ref"])
        sub_errs, sub_props = validate_against_schema(root_schema, resolved, value, pointer)
        errors.extend(sub_errs)
        evaluated_props.update(sub_props)

    if "type" in schema:
        types = schema["type"] if isinstance(schema["type"], list) else [schema["type"]]
        if not any(_type_matches(t, value) for t in types):
            got = "null" if value is None else type(value).__name__
            errors.append(f"{pointer}: expected type {schema['type']}, got {got}")
            return errors, evaluated_props

    if "const" in schema and value != schema["const"]:
        errors.append(f"{pointer}: expected const {schema['const']!r}, got {value!r}")

    if "enum" in schema and value not in schema["enum"]:
        errors.append(f"{pointer}: expected one of {schema['enum']!r}, got {value!r}")

    if isinstance(value, str):
        min_len = schema.get("minLength")
        if isinstance(min_len, int) and len(value) < min_len:
            errors.append(f"{pointer}: string length {len(value)} < minLength {min_len}")

    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if "minimum" in schema and value < schema["minimum"]:
            errors.append(f"{pointer}: {value} < minimum {schema['minimum']}")
        if "exclusiveMinimum" in schema and value <= schema["exclusiveMinimum"]:
            errors.append(f"{pointer}: {value} <= exclusiveMinimum {schema['exclusiveMinimum']}")
        if "maximum" in schema and value > schema["maximum"]:
            errors.append(f"{pointer}: {value} > maximum {schema['maximum']}")

    if isinstance(value, list):
        if "minItems" in schema and len(value) < schema["minItems"]:
            errors.append(f"{pointer}: array length {len(value)} < minItems {schema['minItems']}")
        if "maxItems" in schema and len(value) > schema["maxItems"]:
            errors.append(f"{pointer}: array length {len(value)} > maxItems {schema['maxItems']}")
        prefix_items = schema.get("prefixItems")
        if isinstance(prefix_items, list):
            for idx, item_schema in enumerate(prefix_items):
                if idx < len(value):
                    sub_errs, _ = validate_against_schema(root_schema, item_schema, value[idx], f"{pointer}[{idx}]")
                    errors.extend(sub_errs)
            if "items" in schema:
                for idx in range(len(prefix_items), len(value)):
                    if schema["items"] is False:
                        errors.append(f"{pointer}[{idx}]: additional tuple item not allowed")
                    elif isinstance(schema["items"], dict):
                        sub_errs, _ = validate_against_schema(root_schema, schema["items"], value[idx], f"{pointer}[{idx}]")
                        errors.extend(sub_errs)
        elif isinstance(schema.get("items"), dict):
            for idx, item in enumerate(value):
                sub_errs, _ = validate_against_schema(root_schema, schema["items"], item, f"{pointer}[{idx}]")
                errors.extend(sub_errs)

    if isinstance(value, dict):
        if "maxProperties" in schema and len(value) > schema["maxProperties"]:
            errors.append(f"{pointer}: object has {len(value)} properties > maxProperties {schema['maxProperties']}")
        errors.extend(f'{pointer}: missing required property "{req}"' for req in schema.get("required", []) if req not in value)
        props = schema.get("properties", {})
        if isinstance(props, dict):
            for key, prop_schema in props.items():
                if key in value:
                    evaluated_props.add(key)
                    sub_errs, _ = validate_against_schema(root_schema, prop_schema, value[key], f"{pointer}.{key}")
                    errors.extend(sub_errs)
        addl = schema.get("additionalProperties")
        if addl is not None:
            for key, val in value.items():
                if key in props:
                    continue
                if addl is False:
                    errors.append(f"{pointer}.{key}: additional property not allowed")
                elif isinstance(addl, dict):
                    evaluated_props.add(key)
                    sub_errs, _ = validate_against_schema(root_schema, addl, val, f"{pointer}.{key}")
                    errors.extend(sub_errs)

    if isinstance(schema.get("allOf"), list):
        for branch in schema["allOf"]:
            sub_errs, sub_props = validate_against_schema(root_schema, branch, value, pointer)
            errors.extend(sub_errs)
            evaluated_props.update(sub_props)

    if isinstance(schema.get("oneOf"), list):
        passing: list[set[str]] = []
        for branch in schema["oneOf"]:
            sub_errs, sub_props = validate_against_schema(root_schema, branch, value, pointer)
            if not sub_errs:
                passing.append(sub_props)
        if len(passing) != 1:
            errors.append(f"{pointer}: expected exactly 1 oneOf branch to match, matched {len(passing)}")
        else:
            evaluated_props.update(passing[0])

    if schema.get("unevaluatedProperties") is False and isinstance(value, dict):
        errors.extend(f"{pointer}.{key}: unevaluated property not allowed" for key in value if key not in evaluated_props)

    return errors, evaluated_props


def _check_positive_size(errors: list[str], model_id: str, field: str, value: Any) -> None:
    if value is None:
        return
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        errors.append(f"{model_id}.{field}: expected positive finite number, got {value!r}")


def _is_missing_or_placeholder(value: Any) -> bool:
    if not isinstance(value, str):
        return True
    cleaned = value.strip()
    return not cleaned or cleaned.lower() in PLACEHOLDER_VALUES


def _check_license_repo(
    errors: list[str],
    licenses: dict[str, Any],
    model_id: str,
    field: str,
    repo: Any,
) -> bool:
    if not isinstance(repo, str) or not repo:
        return False
    if repo not in licenses:
        errors.append(f'{model_id}.{field}: repo "{repo}" missing from catalog.licenses')
        return False
    lic = licenses.get(repo)
    if _is_missing_or_placeholder(lic):
        errors.append(
            f'{model_id}.{field}: repo "{repo}" has empty or placeholder license in catalog.licenses ({lic!r})'
        )
        return False
    return True


def validate_model_license_and_attribution(
    entry: dict[str, Any],
    licenses: dict[str, Any] | None = None,
    notices: dict[str, Any] | None = None,
) -> list[str]:
    """Validate that a model entry has a non-empty, non-placeholder license type and attribution/notice."""
    errors: list[str] = []
    mid = str(entry.get("id", "<unknown>"))
    lic_map = licenses if isinstance(licenses, dict) else {}
    notice_map = notices if isinstance(notices, dict) else {}

    has_valid_license = False
    has_license_error = False

    if "license" in entry:
        if _is_missing_or_placeholder(entry.get("license")):
            errors.append(f"{mid}.license: missing, empty, or placeholder license type ({entry.get('license')!r})")
            has_license_error = True
        else:
            has_valid_license = True

    referenced_repos: list[tuple[str, Any]] = []
    attribution_repos: list[tuple[str, Any]] = []
    for repo_key in ("source", "original"):
        if repo_key in entry and entry[repo_key] is not None:
            referenced_repos.append((repo_key, entry[repo_key]))
            attribution_repos.append((repo_key, entry[repo_key]))

    hf = entry.get("hf")
    if _is_record(hf):
        if "repo" in hf and hf["repo"] is not None:
            referenced_repos.append(("hf.repo", hf["repo"]))
            attribution_repos.append(("hf.repo", hf["repo"]))
        for sub_key in ("vocabulary", "mmproj"):
            sub = hf.get(sub_key)
            if _is_record(sub) and "repo" in sub and sub["repo"] is not None:
                referenced_repos.append((f"hf.{sub_key}.repo", sub["repo"]))

    for field, repo in referenced_repos:
        if _is_missing_or_placeholder(repo):
            errors.append(f"{mid}.{field}: empty or placeholder repo reference ({repo!r})")
            has_license_error = True
            continue
        before = len(errors)
        if _check_license_repo(errors, lic_map, mid, field, repo):
            has_valid_license = True
        elif len(errors) > before:
            has_license_error = True

    if not has_valid_license and not has_license_error:
        errors.append(f"{mid}.license: missing license type (no inline license and no licensed repo)")

    has_valid_attribution = False
    has_attribution_error = False

    for attr_key in ("attribution", "notice"):
        if attr_key in entry:
            val = entry.get(attr_key)
            if _is_missing_or_placeholder(val):
                errors.append(f"{mid}.{attr_key}: missing, empty, or placeholder attribution text ({val!r})")
                has_attribution_error = True
            else:
                has_valid_attribution = True

    for field, repo in referenced_repos:
        if isinstance(repo, str) and repo in notice_map:
            notice_val = notice_map.get(repo)
            if _is_missing_or_placeholder(notice_val):
                errors.append(
                    f'{mid}.{field}: repo "{repo}" has empty or placeholder notice in catalog.notices ({notice_val!r})'
                )
                has_attribution_error = True
            else:
                has_valid_attribution = True

    if not has_valid_attribution:
        for _field, repo in attribution_repos:
            if not _is_missing_or_placeholder(repo):
                has_valid_attribution = True
                break

    if not has_valid_attribution and not has_attribution_error:
        errors.append(
            f"{mid}.attribution: missing attribution or notice text "
            "(provide attribution/notice or a valid source/original/hf.repo)"
        )

    return errors


def validate_catalog_licenses_and_attributions(catalog: dict[str, Any]) -> list[str]:
    """Validate license and attribution coverage across all catalog entries, licenses, and notices."""
    errors: list[str] = []
    licenses = catalog.get("licenses", {})
    notices = catalog.get("notices", {})

    if isinstance(licenses, dict):
        for repo, lic in sorted(licenses.items()):
            if _is_missing_or_placeholder(lic):
                errors.append(f'catalog.licenses["{repo}"]: empty or placeholder license type ({lic!r})')

    if isinstance(notices, dict):
        for repo, notice in sorted(notices.items()):
            if _is_missing_or_placeholder(notice):
                errors.append(f'catalog.notices["{repo}"]: empty or placeholder attribution/notice text ({notice!r})')

    for entry in catalog.get("models", []):
        if _is_record(entry):
            errors.extend(validate_model_license_and_attribution(entry, licenses=licenses, notices=notices))

    return errors


def validate_catalog_semantics(catalog: dict[str, Any]) -> list[str]:
    """Check cross-field semantic invariants across `catalog/models.json`."""
    errors: list[str] = []
    id_set: set[str] = set()
    models = catalog.get("models", [])
    licenses = catalog.get("licenses", {})
    former_ids = catalog.get("formerIds", {})

    for entry in models:
        mid = str(entry.get("id", ""))
        if mid in id_set:
            errors.append(f'duplicate model id "{mid}"')
        id_set.add(mid)

    default_model = catalog.get("defaultModel")
    if default_model not in id_set:
        errors.append(f'defaultModel "{default_model}" not found in catalog.models')

    for old_id, target_id in sorted(former_ids.items()):
        if target_id not in id_set:
            errors.append(f'formerIds["{old_id}"] -> "{target_id}" not found in catalog.models')

    for entry in models:
        mid = str(entry.get("id", ""))

        for req_str_key in ("family", "architecture"):
            val = entry.get(req_str_key)
            if not isinstance(val, str) or not val.strip():
                errors.append(f"{mid}.{req_str_key}: required non-empty string")
        if "arch" in entry:
            val = entry["arch"]
            if not isinstance(val, str) or not val.strip():
                errors.append(f"{mid}.arch: must be a non-empty string")
        if "task" in entry:
            task_val = entry["task"]
            if not isinstance(task_val, str) or task_val not in VALID_TASKS:
                errors.append(
                    f"{mid}.task: unsupported task {task_val!r} (expected one of {sorted(VALID_TASKS)})"
                )
        params_b = entry.get("params_b")
        if isinstance(params_b, bool) or not isinstance(params_b, (int, float)) or not math.isfinite(params_b) or params_b <= 0:
            errors.append(f"{mid}.params_b: required positive finite number, got {params_b!r}")
        ctx_len = entry.get("context_length")
        if isinstance(ctx_len, bool) or not isinstance(ctx_len, int) or ctx_len < 128:
            errors.append(f"{mid}.context_length: required integer >= 128, got {ctx_len!r}")

        hf = entry.get("hf")
        if _is_record(hf):
            mmproj = hf.get("mmproj")
            if _is_record(mmproj) and "bytes" in mmproj:
                _check_positive_size(errors, mid, "hf.mmproj.bytes", mmproj.get("bytes"))

        if "shares" in entry and isinstance(entry["shares"], list):
            seen: set[str] = set()
            for target in entry["shares"]:
                if not isinstance(target, str) or target not in id_set:
                    errors.append(f'{mid}.shares: target "{target}" not found in catalog.models')
                elif target in seen:
                    errors.append(f'{mid}.shares: duplicate target "{target}"')
                else:
                    seen.add(target)
            if len(entry["shares"]) < 2:
                errors.append(f"{mid}.shares: shared group must contain at least 2 model ids")

        for size_key in ("bytes", "download", "converted", "loaded", "table", "needs"):
            if size_key in entry:
                _check_positive_size(errors, mid, size_key, entry.get(size_key))

        trans = entry.get("translation")
        if _is_record(trans) and _is_record(trans.get("shortlist")) and "bytes" in trans["shortlist"]:
            _check_positive_size(errors, mid, "translation.shortlist.bytes", trans["shortlist"].get("bytes"))

        opts = entry.get("options")
        if _is_record(opts) and "dtype" in opts and opts["dtype"] is not None:
            if not isinstance(opts["dtype"], str) or opts["dtype"] not in VALID_DTYPES:
                errors.append(f"{mid}.options.dtype: unsupported dtype {opts['dtype']!r}")

        conv = entry.get("conversion")
        if _is_record(conv) and "dtype" in conv and conv["dtype"] is not None:
            if not isinstance(conv["dtype"], str) or conv["dtype"] not in VALID_DTYPES:
                errors.append(f"{mid}.conversion.dtype: unsupported dtype {conv['dtype']!r}")

    # T2582: catalog hygiene & archive invariants (unique names, pinned revisions,
    # symmetric shares, unshared weight duplicate detection, no orphaned licenses/formerIds)
    by_id: dict[str, dict[str, Any]] = {str(e.get("id", "")): e for e in models}
    seen_names: set[str] = set()
    used_repos: set[str] = set()
    repo_revs: dict[str, set[str]] = {}
    weight_groups: dict[tuple[str, str, str], list[str]] = {}

    errors.extend(
        f'formerIds["{old_id}"]: deprecated id still active in catalog.models'
        for old_id in sorted(former_ids)
        if old_id in id_set
    )

    for entry in models:
        mid = str(entry.get("id", ""))
        name = entry.get("name")
        if isinstance(name, str):
            if name in seen_names:
                errors.append(f'{mid}.name: duplicate model display name "{name}"')
            seen_names.add(name)

        for repo_key in ("source", "original"):
            val = entry.get(repo_key)
            if isinstance(val, str) and val:
                used_repos.add(val)

        sh = entry.get("shares")
        if isinstance(sh, list):
            if mid not in sh:
                errors.append(f"{mid}.shares: must include own id")
            sh_set = set(sh)
            for peer_id in sh:
                peer = by_id.get(peer_id)
                if peer is not None:
                    peer_sh = peer.get("shares")
                    if not isinstance(peer_sh, list) or set(peer_sh) != sh_set:
                        errors.append(f'{mid}.shares: asymmetric shares group with "{peer_id}"')

        hf = entry.get("hf")
        if _is_record(hf):
            repo = hf.get("repo")
            rev = hf.get("revision")
            if isinstance(repo, str) and repo:
                used_repos.add(repo)
                if isinstance(rev, str):
                    if not PINNED_REV_RE.match(rev):
                        errors.append(f'{mid}.hf.revision: must be 40-char commit SHA, got "{rev}"')
                    repo_revs.setdefault(repo, set()).add(rev)
                    wkey = (repo, rev, json.dumps(hf.get("weights"), sort_keys=True))
                    weight_groups.setdefault(wkey, []).append(mid)
            for sub_key in ("vocabulary", "mmproj"):
                sub = hf.get(sub_key)
                if _is_record(sub):
                    srepo = sub.get("repo")
                    srev = sub.get("revision")
                    if isinstance(srepo, str) and srepo:
                        used_repos.add(srepo)
                    if isinstance(srev, str) and not PINNED_REV_RE.match(srev):
                        errors.append(f'{mid}.hf.{sub_key}.revision: must be 40-char commit SHA, got "{srev}"')

    for repo, revs in sorted(repo_revs.items()):
        if len(revs) > 1:
            errors.append(f'hf.repo "{repo}": conflicting revisions {sorted(revs)}')

    for (repo, _rev, _w), group_ids in sorted(weight_groups.items()):
        if len(group_ids) > 1:
            group_set = set(group_ids)
            for gid in group_ids:
                gsh = by_id[gid].get("shares")
                if not isinstance(gsh, list) or not group_set.issubset(set(gsh)):
                    errors.append(f'{gid}: duplicate weights for "{repo}" without symmetric shares ({group_ids})')

    errors.extend(validate_catalog_licenses_and_attributions(catalog))

    errors.extend(
        f'catalog.licenses["{orphan}"]: orphaned license entry not referenced by any model'
        for orphan in sorted(set(licenses.keys()) - used_repos)
    )

    return errors


def verify_catalog(catalog_path: Path = CATALOG_PATH, schema_path: Path = SCHEMA_PATH) -> dict[str, Any]:
    """Validate `catalog/models.json` against schema and semantic invariants."""
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    catalog = json.loads(catalog_path.read_text(encoding="utf-8"))

    schema_errors, _ = validate_against_schema(schema, schema, catalog)
    if schema_errors:
        sample = "\n".join(schema_errors[:20])
        raise AssertionError(f"catalog/models.json failed schema validation:\n{sample}")

    semantic_errors = validate_catalog_semantics(catalog)
    if semantic_errors:
        sample = "\n".join(semantic_errors[:20])
        raise AssertionError(f"catalog/models.json failed semantic validation:\n{sample}")

    return {
        "totalModels": len(catalog["models"]),
        "defaultModel": catalog["defaultModel"],
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Validate catalog/models.json against catalog/schema.json and semantic invariants."
    )
    parser.add_argument(
        "--catalog",
        type=Path,
        default=CATALOG_PATH,
        help="Path to catalog JSON file (default: catalog/models.json)",
    )
    parser.add_argument(
        "--schema",
        type=Path,
        default=SCHEMA_PATH,
        help="Path to catalog JSON Schema file (default: catalog/schema.json)",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit machine-readable deterministic JSON output",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        res = verify_catalog(catalog_path=args.catalog, schema_path=args.schema)
    except (OSError, json.JSONDecodeError, ValueError, AssertionError) as exc:
        if args.json:
            print(json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False, sort_keys=True))
        else:
            print(f"verify_catalog: error: {exc}", file=sys.stderr)
        return 1

    if args.json:
        payload = {"ok": True, "totalModels": res["totalModels"], "defaultModel": res["defaultModel"]}
        print(json.dumps(payload, ensure_ascii=False, sort_keys=True))
    else:
        print(f"verify_catalog: ok ({res['totalModels']} models, default={res['defaultModel']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
