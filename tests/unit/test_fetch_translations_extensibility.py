# tests/unit/test_fetch_translations_extensibility.py (T1369)
from __future__ import annotations

import hashlib
import importlib.util
import sys
from pathlib import Path

import pytest

SCRIPT_PATH = Path(__file__).resolve().parents[2] / "scripts" / "fetch_translations.py"


def _load_fetch_translations():
    spec = importlib.util.spec_from_file_location("fetch_translations_mod", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _sha(seed: str) -> str:
    return hashlib.sha256(seed.encode()).hexdigest()


def test_active_models_table_is_valid_and_notice_matches():
    mod = _load_fetch_translations()
    specs = mod.validate_models_table(mod.MODELS)
    ids = [s.pair_id for s in specs]
    assert ids == ["en-ja-3.0", "ja-en-3.0", "ja-en-3.1"]
    assert specs[0].shared_vocab is False
    assert specs[0].sentence_space == ""
    assert specs[1].shared_vocab is True
    assert specs[1].sentence_space == " "
    assert "en-ja 3.0, ja-en 3.0 and ja-en 3.1" in mod.NOTICE


@pytest.mark.parametrize(
    ("from_lang", "to_lang", "shared_vocab", "expected_space"),
    [
        ("zh", "en", False, " "),
        ("en", "zh", False, ""),
        ("ko", "en", False, " "),
        ("de", "en", True, " "),
        ("fr", "en", True, " "),
    ],
)
def test_plan_remote_settings_pair_for_additional_languages(
    from_lang: str, to_lang: str, shared_vocab: bool, expected_space: str
):
    mod = _load_fetch_translations()
    pair = f"{from_lang}{to_lang}"
    records = [
        {
            "fromLang": from_lang,
            "toLang": to_lang,
            "version": "1.0",
            "name": f"model.{pair}.intgemm.alphas.bin",
            "decompressedSize": 20_000_000,
            "decompressedHash": _sha(f"{pair}-model-raw"),
            "attachment": {
                "location": f"main-workspace/translations-models-v2/{pair}-model.zst",
                "size": 12_000_000,
                "hash": _sha(f"{pair}-model-zst"),
            },
        },
        {
            "fromLang": from_lang,
            "toLang": to_lang,
            "version": "1.0",
            "name": f"lex.50.50.{pair}.s2t.bin",
            "decompressedSize": 4_000_000,
            "decompressedHash": _sha(f"{pair}-lex-raw"),
            "attachment": {
                "location": f"main-workspace/translations-models-v2/{pair}-lex.zst",
                "size": 1_800_000,
                "hash": _sha(f"{pair}-lex-zst"),
            },
        },
    ]
    if shared_vocab:
        records.append(
            {
                "fromLang": from_lang,
                "toLang": to_lang,
                "version": "1.0",
                "name": f"vocab.{pair}.spm",
                "decompressedSize": 900_000,
                "decompressedHash": _sha(f"{pair}-vocab-raw"),
                "attachment": {
                    "location": f"main-workspace/translations-models-v2/{pair}-vocab.zst",
                    "size": 450_000,
                    "hash": _sha(f"{pair}-vocab-zst"),
                },
            }
        )
    else:
        records.extend(
            {
                "fromLang": from_lang,
                "toLang": to_lang,
                "version": "1.0",
                "name": f"{prefix}.{pair}.spm",
                "decompressedSize": 700_000,
                "decompressedHash": _sha(f"{pair}-{prefix}-raw"),
                "attachment": {
                    "location": f"main-workspace/translations-models-v2/{pair}-{prefix}.zst",
                    "size": 320_000,
                    "hash": _sha(f"{pair}-{prefix}-zst"),
                },
            }
            for prefix in ("srcvocab", "trgvocab")
        )

    spec = mod.plan_remote_settings_pair(records, from_lang, to_lang, version="1.0")
    assert spec.pair_id == f"{from_lang}-{to_lang}-1.0"
    assert spec.shared_vocab is shared_vocab
    assert spec.sentence_space == expected_space
    assert spec.shortlist_file == f"lex.50.50.{pair}.s2t.bin"


def test_held_validates_length_and_sha256_and_unknown_pair_rejected(tmp_path: Path):
    mod = _load_fetch_translations()
    payload = b"marian-payload"
    digest = hashlib.sha256(payload).hexdigest()
    assert mod.held(payload, len(payload), digest) is None
    assert "bytes, not" in mod.held(payload, len(payload) + 1, digest)
    assert "sha256" in mod.held(payload, len(payload), "0" * 64)

    with pytest.raises(SystemExit, match="Unknown translation pair"):
        mod.main(tmp_path, selected_pairs=["zh-en-1.0"])
