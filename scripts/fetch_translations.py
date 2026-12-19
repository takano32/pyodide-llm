# scripts/fetch_translations.py (T648.5, T1369, T2615)
# Mozilla's Firefox Translations models of English and Japanese, for the site: each model's file, its vocabularies and
# its shortlist, as Firefox fetches them, into <folder>/<model>/<the record's name>. The Makefile cuts the models and the
# shortlists into the site's parts of 8 MiB and copies the vocabularies (public/models/translations/; T648.4's page
# reads them there).
#
#   python3 scripts/fetch_translations.py <folder> [--pairs en-ja-3.0,ja-en-3.1]
#
# Firefox lists them in Remote Settings' collection translations-models-v2 (FIREFOX's records) and fetches each
# attachment from its CDN, which says no CORS, so a page cannot: the site serves them (T648). What is fetched is
# written down here, record by record, as a Hugging Face entry names its revision: the attachment's address, its
# length and sha256 as the collection gave them, and the length and sha256 of what zstd unpacks it to
# (decompressedSize, decompressedHash). The newest version is not looked up: a new one of Mozilla's comes in by a
# change to this table, and every build of one commit serves the same bytes. A file that is there and holds its length
# and sha256 is not fetched again; one that does not is an error (it is deleted, to be fetched by the next build).
#
# The three models (the owner, T648 (4)): en-ja 3.0, and ja-en in two versions: 3.0, the desktop's ("base", 6 + 2
# layers of 512), and 3.1, Android's ("base-memory", 6 + 4 of 384; filter_expression env.appinfo.OS == 'Android').
# ja-en's two vocabularies are one file (the same sha256), kept by each model as its own.
#
# The files are Mozilla's, under the MPL-2.0 (mozilla/translations' README): LICENSE.txt beside them says so, and holds
# the licence's text (this repository's LICENSE, which is the MPL-2.0's as it is).
#
# zstd is Python's own (compression.zstd, from 3.14): imported lazily so metadata, validation, and extension helpers
# work on any Python 3.11+ interpreter.
from __future__ import annotations

import hashlib
import importlib
import re
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE / "tests" / "lib"))
download: Callable[..., Path] = cast(Callable[..., Path], importlib.import_module("fetching").download)

CDN = "https://firefox-settings-attachments.cdn.mozilla.net/"
FIREFOX = "https://firefox.settings.services.mozilla.com/v1/buckets/main/collections/translations-models-v2/records"
# a model -> its files: (the record's name, the attachment's location, its length, its sha256, the unpacked length,
# its sha256). Read off FIREFOX on 2026-11-05.
# Note: tests/contracts/models-shared.ts parses this table line-by-line; preserve indentation and tuple layout.
MODELS = {
    "en-ja-3.0": [
        ("model.enja.intgemm.alphas.bin", "main-workspace/translations-models-v2/a01a5318-41c7-4266-8fe1-66c105d6d711.zst",
         32_431_590, "f92259b9904812350b71f440c3328f3e2e856f31c1a3ab6002756380dd908e00",
         43_849_787, "59ae659f9bb63e4f81f474fe3c03d3f4499434b5f9e779fab7c12a45f31fd562"),
        ("srcvocab.enja.spm", "main-workspace/translations-models-v2/d10e4482-b9ba-4565-ab44-5ba3cebcf94b.zst",
         345_747, "dd1e93d625d9a8d8a42f75255343f302ea37527933eda1a490652b66a7408a64",
         796_275, "970c98d174fc01e0339fbabbf45af36a4be3f26f819ec1a5ea1189f71e091889"),
        ("trgvocab.enja.spm", "main-workspace/translations-models-v2/e54d177c-1131-4fbf-90ea-6741a98d6675.zst",
         361_180, "5384abf34f0e1298f795bd14909a577272059041e60f91a5eb10500e35d0ee98",
         827_144, "3b3d9f8f3a034d98d0a476f1794fa79c01e4e98a967ceb6777a66ba2d03ec1e1"),
        ("lex.50.50.enja.s2t.bin", "main-workspace/translations-models-v2/83e22dc9-40c4-4ac1-8c25-5d3877b5f628.zst",
         1_751_977, "8954d5b63432366992b22ad2aaa11895e2643014835049fe677655540a705915",
         4_128_360, "edfb7eb47b98a2689b804ab3614c31b24f1257aa54b1154da3d85e1ae8152d9f"),
    ],
    "ja-en-3.0": [
        ("model.jaen.intgemm.alphas.bin", "main-workspace/translations-models-v2/53a52e41-5abb-4705-9ba8-8dbc07614bdc.zst",
         41_929_252, "c0c9f2e48979f022e16271049d96dbef9aa28f8fddc2d1db8fa0c399dec903f7",
         59_504_955, "a9bf800679bba570520e1161d7b4fbfcb957add32ca35812134add85689752ad"),
        ("vocab.jaen.spm", "main-workspace/translations-models-v2/2566c4c6-4b9f-4d94-8898-38dbda231813.zst",
         617_539, "f41f32e36f879643a47fedbd0616fa12f416da62e23af8620ee4fc7705217acc",
         1_443_222, "5cb217758bae05877bb3f0c2f612e4e7c1e4cb03c10db11f4a47098d7ae62919"),
        ("lex.50.50.jaen.s2t.bin", "main-workspace/translations-models-v2/3fe6eec6-c9fa-4262-85d1-a773ece70b6c.zst",
         3_358_329, "e6715f3e8a9d2ff08004b8185305de73906d7c31352f99a7f0424b4bf96a9422",
         9_346_816, "8f858a72fcbaa476c582577b04d6f5f89d645d2335b0b4a794c2706d4b1f75ff"),
    ],
    "ja-en-3.1": [
        ("model.jaen.intgemm.alphas.bin", "main-workspace/translations-models-v2/74c6f502-909a-4683-a5f3-e1283ad086a9.zst",
         31_973_916, "dadb385632174c77ab57c130c9e3cab1cd1a6874fe85b799a8b0af439fe78c91",
         43_977_787, "3a603e20bfe1be86071913f9e23ab5129075bc0a8490151020ac4821e4f17302"),
        ("vocab.jaen.spm", "main-workspace/translations-models-v2/9c331ae2-c079-425a-908b-c1a3192dcfaa.zst",
         617_539, "f41f32e36f879643a47fedbd0616fa12f416da62e23af8620ee4fc7705217acc",
         1_443_222, "5cb217758bae05877bb3f0c2f612e4e7c1e4cb03c10db11f4a47098d7ae62919"),
        ("lex.50.50.jaen.s2t.bin", "main-workspace/translations-models-v2/55f9a9f0-891f-448b-85b7-d62488b45b1e.zst",
         3_359_102, "571403c44adfa4d545e9e4d537e0e7e56ab6bc3858669db7545c70b0bf39f31e",
         9_348_172, "525f412f0d210536c2933c78ae395fa0bf2b5ee6cc5dda61ebc2e79410ebaee4"),
    ],
}

# Target-language sentence join separators used when adding new Firefox Translations pairs
# (mirrors src/python/engine/translating.py SPACES for active pairs and documents CJK/Latin extensions).
EXTENSION_LANGUAGE_SPACES: dict[str, str] = {
    "en": " ",
    "ja": "",
    "zh": "",
    "ko": " ",
    "de": " ",
    "fr": " ",
    "es": " ",
    "it": " ",
    "pt": " ",
    "ru": " ",
}

_PAIR_ID_RE = re.compile(r"^([a-z]{2,3})-([a-z]{2,3})-(\d+(?:\.\d+)*)$")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_USAGE = "python3 fetch_translations.py <folder> [--pairs pair1,pair2]"


@dataclass(frozen=True)
class TranslationFileSpec:
    name: str
    location: str
    packed_size: int
    packed_sha256: str
    unpacked_size: int
    unpacked_sha256: str

    def as_tuple(self) -> tuple[str, str, int, str, int, str]:
        return (
            self.name,
            self.location,
            self.packed_size,
            self.packed_sha256,
            self.unpacked_size,
            self.unpacked_sha256,
        )


@dataclass(frozen=True)
class TranslationPairSpec:
    pair_id: str
    from_lang: str
    to_lang: str
    version: str
    model_file: str
    src_vocab_file: str
    trg_vocab_file: str
    shortlist_file: str | None
    shared_vocab: bool
    sentence_space: str
    files: tuple[TranslationFileSpec, ...]


def describe_pair(
    pair_id: str,
    entries: list[tuple[str, str, int, str, int, str]],
) -> TranslationPairSpec:
    """Parse a MODELS entry into a validated, data-driven TranslationPairSpec."""
    match = _PAIR_ID_RE.match(pair_id)
    if not match:
        raise ValueError(f"Invalid translation pair id {pair_id!r}; expected '<from>-<to>-<version>'")
    from_lang, to_lang, version = match.groups()
    if to_lang not in EXTENSION_LANGUAGE_SPACES:
        raise ValueError(f"Unsupported target language {to_lang!r} in {pair_id!r}")

    specs = tuple(TranslationFileSpec(*row) for row in entries)
    model_files = [s.name for s in specs if s.name.startswith("model.") and s.name.endswith(".bin")]
    shared_vocabs = [s.name for s in specs if s.name.startswith("vocab.") and s.name.endswith(".spm")]
    src_vocabs = [s.name for s in specs if s.name.startswith("srcvocab.") and s.name.endswith(".spm")]
    trg_vocabs = [s.name for s in specs if s.name.startswith("trgvocab.") and s.name.endswith(".spm")]
    shortlists = [s.name for s in specs if s.name.startswith("lex.") and s.name.endswith(".bin")]

    if len(model_files) != 1:
        raise ValueError(f"{pair_id}: expected exactly 1 model.*.bin file, found {model_files}")
    if shared_vocabs:
        if src_vocabs or trg_vocabs or len(shared_vocabs) != 1:
            raise ValueError(f"{pair_id}: ambiguous vocabulary files")
        src_vocab = trg_vocab = shared_vocabs[0]
        shared = True
    else:
        if len(src_vocabs) != 1 or len(trg_vocabs) != 1:
            raise ValueError(f"{pair_id}: expected 1 srcvocab.*.spm and 1 trgvocab.*.spm")
        src_vocab, trg_vocab = src_vocabs[0], trg_vocabs[0]
        shared = False

    return TranslationPairSpec(
        pair_id=pair_id,
        from_lang=from_lang,
        to_lang=to_lang,
        version=version,
        model_file=model_files[0],
        src_vocab_file=src_vocab,
        trg_vocab_file=trg_vocab,
        shortlist_file=shortlists[0] if shortlists else None,
        shared_vocab=shared,
        sentence_space=EXTENSION_LANGUAGE_SPACES[to_lang],
        files=specs,
    )


def validate_models_table(
    models: dict[str, list[tuple[str, str, int, str, int, str]]] = MODELS,
) -> list[TranslationPairSpec]:
    """Validate every pair entry, file size, and SHA-256 digest in a MODELS table."""
    specs: list[TranslationPairSpec] = []
    for pair_id, entries in models.items():
        pair = describe_pair(pair_id, entries)
        seen_names: set[str] = set()
        for item in pair.files:
            if item.name in seen_names:
                raise ValueError(f"{pair_id}: duplicate artifact {item.name!r}")
            seen_names.add(item.name)
            if item.packed_size <= 0 or item.unpacked_size <= 0:
                raise ValueError(f"{pair_id}/{item.name}: sizes must be positive")
            if not _SHA256_RE.match(item.packed_sha256):
                raise ValueError(f"{pair_id}/{item.name}: invalid packed sha256")
            if not _SHA256_RE.match(item.unpacked_sha256):
                raise ValueError(f"{pair_id}/{item.name}: invalid unpacked sha256")
            if not item.location.endswith(".zst"):
                raise ValueError(f"{pair_id}/{item.name}: location must end with .zst")
        specs.append(pair)
    return specs


def plan_remote_settings_pair(
    records: list[dict[str, Any]],
    from_lang: str,
    to_lang: str,
    version: str | None = None,
) -> TranslationPairSpec:
    """Build a data-driven TranslationPairSpec from Firefox Remote Settings translations-models-v2 records.

    Enables adding new language pairs (e.g. zh-en, en-zh, ko-en, de-en, fr-en) without hardcoding pair logic.
    """
    matching = [
        r for r in records
        if r.get("fromLang") == from_lang
        and r.get("toLang") == to_lang
        and (version is None or r.get("version") == version)
    ]
    if not matching:
        raise ValueError(f"No Remote Settings records found for {from_lang}->{to_lang} (version={version!r})")

    resolved_version = version or str(matching[0].get("version", ""))
    if not resolved_version:
        raise ValueError(f"Missing version for {from_lang}->{to_lang}")
    matching = [r for r in matching if str(r.get("version", "")) == resolved_version]

    rows: list[tuple[str, str, int, str, int, str]] = []
    for rec in matching:
        raw_att = rec.get("attachment")
        att: dict[str, Any] = cast(dict[str, Any], raw_att) if isinstance(raw_att, dict) else {}
        name = str(rec.get("name", ""))
        location = str(att.get("location", ""))
        packed_size = int(att.get("size", 0))
        packed_hash = str(att.get("hash", ""))
        unpacked_size = int(rec.get("decompressedSize", 0))
        unpacked_hash = str(rec.get("decompressedHash", ""))
        rows.append((name, location, packed_size, packed_hash, unpacked_size, unpacked_hash))

    pair_id = f"{from_lang}-{to_lang}-{resolved_version}"
    spec = describe_pair(pair_id, rows)
    validate_models_table({pair_id: rows})
    return spec


def build_notice(models: dict[str, list[tuple[str, str, int, str, int, str]]] = MODELS) -> str:
    """Generate the MPL-2.0 LICENSE.txt header dynamically from the active MODELS keys."""
    if not models:
        raise ValueError("models table must not be empty")
    labels = [f"{p.from_lang}-{p.to_lang} {p.version}" for p in (describe_pair(k, v) for k, v in models.items())]
    if len(labels) == 1:
        joined = labels[0]
    elif len(labels) == 2:
        joined = f"{labels[0]} and {labels[1]}"
    else:
        joined = ", ".join(labels[:-1]) + f" and {labels[-1]}"
    return (
        f"Mozilla's Firefox Translations models: {joined}, with their vocabularies and shortlists,\n"
        "as Firefox fetches them (Remote Settings' collection translations-models-v2, unpacked from zstd and not changed).\n"
        "They are Mozilla's, under the Mozilla Public License 2.0 (https://github.com/mozilla/translations), whose text follows.\n\n"
    )


NOTICE = build_notice(MODELS)


def _decompress_zstd(packed_bytes: bytes) -> bytes:
    """Decompress zstd payloads using Python 3.14+ compression.zstd (lazy import)."""
    try:
        zstd: Any = importlib.import_module("compression.zstd")
    except ImportError as exc:
        raise SystemExit(
            f"fetch_translations.py unpacks zstd with Python's compression.zstd, which Python 3.14 has: this is {sys.version.split()[0]}"
        ) from exc
    return bytes(zstd.decompress(packed_bytes))


def held(data: bytes, length: int, sha256: str) -> str | None:
    """None if data is length bytes of that sha256, else what is wrong, in words"""
    if len(data) != length:
        return f"{len(data):,} bytes, not {length:,}"
    if (got := hashlib.sha256(data).hexdigest()) != sha256:
        return f"sha256 {got}, not {sha256}"
    return None


def fetched(folder: Path, name: str, location: str, size: int, sha256: str, length: int, unpacked: str) -> Path:
    """folder/name, unpacked from the attachment at location, held to both lengths and sha256s"""
    target = folder / name
    if target.exists():
        if (wrong := held(target.read_bytes(), length, unpacked)) is None:
            return target
        target.unlink()
        raise SystemExit(f"{target}: {wrong} (deleted: the next build fetches it again)")
    folder.mkdir(parents=True, exist_ok=True)
    def _log_retry(error: object) -> None:
        print(f"{name}: {error}; again", file=sys.stderr)

    packed: Path = download(CDN + location, folder / (name + ".zst"), said=_log_retry)
    try:
        packed_bytes = packed.read_bytes()
        if wrong := held(packed_bytes, size, sha256):
            raise SystemExit(f"{CDN + location} ({name}): {wrong}")
        data = _decompress_zstd(packed_bytes)
        if wrong := held(data, length, unpacked):
            raise SystemExit(f"{CDN + location} ({name}) unpacked to {wrong}")
    finally:
        packed.unlink(missing_ok=True)
    partial = target.with_suffix(target.suffix + ".part")
    partial.write_bytes(data)
    partial.rename(target)
    return target


def parse_cli_args(argv: Sequence[str]) -> tuple[Path, list[str] | None]:
    """Validate CLI arguments and return (output_folder, selected_pairs | None)."""
    args = list(argv)
    if len(args) == 1:
        folder_arg = args[0].strip()
        if not folder_arg or folder_arg.startswith("-"):
            raise SystemExit(_USAGE)
        return Path(folder_arg), None
    if len(args) == 3 and args[1] == "--pairs":
        folder_arg = args[0].strip()
        if not folder_arg or folder_arg.startswith("-"):
            raise SystemExit(_USAGE)
        pairs = list(dict.fromkeys(p.strip() for p in args[2].split(",") if p.strip()))
        if not pairs:
            raise SystemExit("Empty --pairs value: specify one or more comma-separated pair IDs")
        return Path(folder_arg), pairs
    raise SystemExit(_USAGE)


def main(root: Path, selected_pairs: list[str] | None = None) -> None:
    validate_models_table(MODELS)
    if selected_pairs is not None:
        if not selected_pairs:
            raise SystemExit("Empty --pairs value: specify one or more comma-separated pair IDs")
        deduped = list(dict.fromkeys(selected_pairs))
        unknown = [p for p in deduped if p not in MODELS]
        if unknown:
            raise SystemExit(f"Unknown translation pair(s): {', '.join(unknown)} (available: {', '.join(MODELS)})")
        active = {p: MODELS[p] for p in deduped}
    else:
        active = MODELS
    root.mkdir(parents=True, exist_ok=True)
    for model, files in active.items():
        for name, location, size, sha256, length, unpacked in files:
            path = fetched(root / model, name, location, size, sha256, length, unpacked)
            print(f"{model}/{name}: {path.stat().st_size:,} bytes")
    license_text = build_notice(active) + (HERE / "LICENSE").read_text(encoding="utf-8")
    license_path = root / "LICENSE.txt"
    if not license_path.is_file() or license_path.read_text(encoding="utf-8") != license_text:
        license_path.write_text(license_text, encoding="utf-8")


if __name__ == "__main__":
    if any(a in ("-h", "--help") for a in sys.argv[1:]):
        print(f"Usage: {_USAGE}")
        raise SystemExit(0)
    folder, pairs = parse_cli_args(sys.argv[1:])
    main(folder, pairs)
