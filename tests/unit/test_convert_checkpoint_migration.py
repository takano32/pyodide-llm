"""Unit tests for T1597: legacy checkpoint migration guidance and auto-reconversion trigger UX."""

from __future__ import annotations

from typing import Any

import pytest
from convert.version import (
    CONVERTER,
    MAX_COMPATIBLE_CONVERTER,
    MIN_COMPATIBLE_CONVERTER,
    CheckpointMigrationPlan,
    plan_checkpoint_migration,
    plan_manifest_migration,
)


def test_current_version_passes_through_without_reconversion() -> None:
    plan = plan_checkpoint_migration(CONVERTER, model_name="TinyLlama-1.1B")
    assert isinstance(plan, CheckpointMigrationPlan)
    assert plan.status == "current"
    assert plan.action == "load"
    assert plan.stored_version == CONVERTER
    assert plan.current_version == CONVERTER
    assert plan.needs_reconvert is False
    assert plan.auto_reconvert is False
    assert plan.delete_stale_cache is False
    assert "TinyLlama-1.1B" in plan.message
    assert f"v{CONVERTER}" in plan.message
    assert "ready to load" in plan.message

    manifest_plan = plan_manifest_migration({"converter": CONVERTER, "name": "Qwen2.5-0.5B"})
    assert manifest_plan.status == "current"
    assert manifest_plan.needs_reconvert is False
    assert "Qwen2.5-0.5B" in manifest_plan.message


def test_legacy_unversioned_and_older_versions_trigger_auto_reconversion() -> None:
    # Legacy v1 manifests omit the "converter" field altogether
    legacy_plan = plan_manifest_migration({"name": "Legacy-Model"})
    assert legacy_plan.status == "outdated"
    assert legacy_plan.action == "reconvert"
    assert legacy_plan.stored_version is None
    assert legacy_plan.current_version == CONVERTER
    assert legacy_plan.needs_reconvert is True
    assert legacy_plan.auto_reconvert is True
    assert legacy_plan.delete_stale_cache is True
    assert "legacy v1 (unversioned)" in legacy_plan.message
    assert "re-converted automatically" in legacy_plan.message
    assert "Legacy-Model" in legacy_plan.message

    # Every historical version < CONVERTER triggers stale-cache cleanup + automatic reconversion
    for old_ver in (MIN_COMPATIBLE_CONVERTER, 7, CONVERTER - 1):
        plan = plan_checkpoint_migration(old_ver)
        assert plan.status == "outdated"
        assert plan.action == "reconvert"
        assert plan.stored_version == old_ver
        assert plan.needs_reconvert is True
        assert plan.auto_reconvert is True
        assert plan.delete_stale_cache is True
        assert f"v{old_ver}" in plan.message
        assert f"v{CONVERTER}" in plan.message


def test_outdated_offline_checkpoint_gives_manual_reconvert_guidance() -> None:
    plan = plan_manifest_migration(
        {"converter": CONVERTER - 2, "name": "Local-File-Model"},
        can_auto_reconvert=False,
    )
    assert plan.status == "outdated"
    assert plan.action == "reconvert"
    assert plan.needs_reconvert is True
    assert plan.auto_reconvert is False
    assert plan.delete_stale_cache is True
    assert "Local-File-Model" in plan.message
    assert "Re-convert from the original model weights" in plan.message
    assert "automatically" not in plan.message


def test_future_version_refuses_auto_reconvert_and_guides_app_upgrade() -> None:
    for future_ver in (CONVERTER + 1, MAX_COMPATIBLE_CONVERTER):
        plan = plan_checkpoint_migration(future_ver, model_name="NextGen-Model")
        assert plan.status == "future"
        assert plan.action == "upgrade_app"
        assert plan.stored_version == future_ver
        assert plan.needs_reconvert is False
        assert plan.auto_reconvert is False
        assert plan.delete_stale_cache is False
        assert f"v{future_ver}" in plan.message
        assert f"v{CONVERTER}" in plan.message
        assert "update the app" in plan.message


@pytest.mark.parametrize("bad_version", [0, -1, True, False, "14", 14.0, MAX_COMPATIBLE_CONVERTER + 1])
def test_corrupted_or_out_of_range_versions_raise_value_error(bad_version: Any) -> None:
    with pytest.raises(ValueError, match="Invalid checkpoint converter version"):
        plan_checkpoint_migration(bad_version)
    with pytest.raises(ValueError, match="Invalid checkpoint converter version"):
        plan_manifest_migration({"converter": bad_version})


@pytest.mark.parametrize("bad_manifest", [None, "{}", [14], 14])
def test_non_mapping_manifest_raises_type_error(bad_manifest: Any) -> None:
    with pytest.raises(TypeError, match="manifest must be a mapping"):
        plan_manifest_migration(bad_manifest)


def test_blank_model_name_falls_back_to_generic_label() -> None:
    plan = plan_manifest_migration({"converter": CONVERTER - 1, "name": "   "})
    assert plan.message.startswith("Stored checkpoint uses outdated converter format")
