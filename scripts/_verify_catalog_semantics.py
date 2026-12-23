"""scripts/_verify_catalog_semantics.py: Semantic & license invariants for catalog/models.json (T3161.3.2)."""

from __future__ import annotations

import json
import math
import re
from typing import Any, TypeGuard, cast

VALID_DTYPES = frozenset({"int8", "int6", "int4", "ternary", "float16", "float32", "mxfp4"})
VALID_GROUPS = frozenset({"site", "original", "hf"})
VALID_TASKS = frozenset(
    {"text-generation", "vision", "audio", "embedding", "reranking", "seq2seq", "translation", "tts"}
)
# T3156.2.1: Explicit allowlist of legitimately non-HF entries (8 site-hosted checkpoints,
# 3 Firefox Translations Marian models, and 1 legacy direct-URL unquantized checkpoint).
# All other catalog entries MUST provide valid `hf` and `download` metadata.
NON_HF_EXEMPT_IDS = frozenset(
    {
        "tiny-lm",
        "firefox-en-ja",
        "firefox-ja-en-android",
        "firefox-ja-en",
        "llm-jp-3-150m",
        "stories260K",
        "stories3_5M",
        "stories15M",
        "stories42M",
        "tiny-lm-f16",
        "stories15M-f32",
        "stories42M-f32",
    }
)
PINNED_REV_RE = re.compile(r"^[0-9a-f]{40}$")
PLACEHOLDER_VALUES = frozenset({"tbd", "todo", "unknown", "none"})


def _is_record(value: Any) -> TypeGuard[dict[str, Any]]:
    return isinstance(value, dict)


def _is_non_empty_str(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _is_valid_non_hf_entry(entry: dict[str, Any]) -> bool:
    """Return True iff `entry` is an explicitly allowlisted site/translation/legacy entry."""
    mid = entry.get("id")
    if not isinstance(mid, str) or mid not in NON_HF_EXEMPT_IDS:
        return False
    if entry.get("group") not in ("site", "original"):
        return False
    if not _is_non_empty_str(entry.get("source")):
        return False
    raw_bytes = entry.get("bytes")
    if isinstance(raw_bytes, bool) or not isinstance(raw_bytes, int) or raw_bytes <= 0:
        return False

    if _is_non_empty_str(entry.get("checkpoint")) and _is_non_empty_str(entry.get("tokenizer")):
        return True

    trans = entry.get("translation")
    if _is_record(trans) and all(
        _is_non_empty_str(trans.get(k)) for k in ("folder", "model", "source", "target", "from", "to")
    ):
        return True

    url = entry.get("url")
    return _is_record(url) and _is_non_empty_str(url.get("checkpoint")) and _is_non_empty_str(url.get("tokenizer"))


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
        for sub_key in ("vocabulary", "mmproj", "dflash"):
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
    raw_licenses = catalog.get("licenses", {})
    raw_notices = catalog.get("notices", {})
    licenses: dict[str, Any] = cast(dict[str, Any], raw_licenses) if isinstance(raw_licenses, dict) else {}
    notices: dict[str, Any] = cast(dict[str, Any], raw_notices) if isinstance(raw_notices, dict) else {}

    for repo, lic in sorted(licenses.items()):
        if _is_missing_or_placeholder(lic):
            errors.append(f'catalog.licenses["{repo}"]: empty or placeholder license type ({lic!r})')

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

    catalog_groups = catalog.get("groups")
    for entry in models:
        mid = str(entry.get("id", ""))

        group_val = entry.get("group")
        if (
            not isinstance(group_val, str)
            or group_val not in VALID_GROUPS
            or (isinstance(catalog_groups, dict) and group_val not in catalog_groups)
        ):
            errors.append(f"{mid}.group: required group in {sorted(VALID_GROUPS)}, got {group_val!r}")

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
        if group_val == "hf" or not _is_valid_non_hf_entry(entry):
            if not _is_record(hf) or not all(_is_non_empty_str(hf.get(k)) for k in ("repo", "revision", "weights")):
                errors.append(
                    f"{mid}.hf: required for non-exempt model entry "
                    "(must provide non-empty repo, revision, and weights)"
                )
            dl_val = entry.get("download")
            if isinstance(dl_val, bool) or not isinstance(dl_val, int) or dl_val <= 0:
                errors.append(
                    f"{mid}.download: required positive integer for non-exempt model entry, got {dl_val!r}"
                )
        if _is_record(hf):
            mmproj = hf.get("mmproj")
            if _is_record(mmproj) and "bytes" in mmproj:
                _check_positive_size(errors, mid, "hf.mmproj.bytes", mmproj.get("bytes"))
            dflash = hf.get("dflash")
            if _is_record(dflash) and "bytes" in dflash:
                _check_positive_size(errors, mid, "hf.dflash.bytes", dflash.get("bytes"))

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

        raw_sh = entry.get("shares")
        if isinstance(raw_sh, list):
            sh = cast(list[str], raw_sh)
            if mid not in sh:
                errors.append(f"{mid}.shares: must include own id")
            sh_set = set(sh)
            for peer_id in sh:
                peer = by_id.get(peer_id)
                if peer is not None:
                    peer_sh = peer.get("shares")
                    if not isinstance(peer_sh, list) or set(cast(list[str], peer_sh)) != sh_set:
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
            for sub_key in ("vocabulary", "mmproj", "dflash"):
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
                if not isinstance(gsh, list) or not group_set.issubset(set(cast(list[str], gsh))):
                    errors.append(f'{gid}: duplicate weights for "{repo}" without symmetric shares ({group_ids})')

    errors.extend(validate_catalog_licenses_and_attributions(catalog))

    errors.extend(
        f'catalog.licenses["{orphan}"]: orphaned license entry not referenced by any model'
        for orphan in sorted(set(licenses.keys()) - used_repos)
    )

    return errors
