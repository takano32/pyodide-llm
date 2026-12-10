"""Unit tests for src/python/engine/branches.py (T949.3.1)."""

from __future__ import annotations

import json

import pytest
from engine.branches import (
    BranchError,
    ConversationTree,
    deserialize_tree_json,
    migrate_flat_messages,
    serialize_tree_json,
)


def test_branch_edit_regenerate_switch_and_kv_rewind() -> None:
    tree = ConversationTree()
    u1 = tree.add_message(None, "user", "Explain WebGPU.", token_count=12)
    a1 = tree.add_message(u1.id, "assistant", "WebGPU is a modern browser GPU API.", token_count=20)

    # Regenerate assistant response -> 2 branches under u1
    a2 = tree.regenerate_branch(a1.id, "WebGPU exposes low-level compute and render pipelines.", token_count=24)
    assert tree.get_sibling_info(a2.id) == (2, 2)
    assert [n.id for n in tree.active_path()] == [u1.id, a2.id]

    # Prefix KV rewind when switching back to a1 keeps u1's 12 tokens
    rewind = tree.compute_kv_rewind_offset(a2.id, a1.id)
    assert rewind == {"lca_depth": 1, "kept_tokens": 12, "rewind_to_message_index": 0}

    switched = tree.switch_sibling(a2.id, -1)
    assert switched.id == a1.id
    assert tree.get_sibling_info(a1.id) == (1, 2)
    assert [n.content for n in tree.active_path()] == [u1.content, a1.content]

    # Edit root user message -> creates root sibling
    u2 = tree.edit_and_branch(u1.id, "Explain WASM SIMD.", token_count=10)
    assert tree.get_sibling_info(u2.id) == (2, 2)
    assert [n.id for n in tree.active_path()] == [u2.id]

    # JSON round-trip preserves structure and active branch
    raw = serialize_tree_json(tree)
    restored = deserialize_tree_json(raw)
    assert [n.id for n in restored.active_path()] == [u2.id]
    assert restored.get_sibling_info(u2.id) == (2, 2)


def test_flat_history_migration_and_errors() -> None:
    legacy = json.dumps(
        {
            "messages": [
                {"role": "system", "content": "Be concise."},
                {"role": "user", "content": "Hi", "token_count": 3},
                {"role": "assistant", "content": "Hello!", "token_count": 4},
            ]
        }
    )
    migrated = deserialize_tree_json(legacy)
    assert [n.role for n in migrated.active_path()] == ["system", "user", "assistant"]
    assert [n.content for n in migrated.active_path()] == ["Be concise.", "Hi", "Hello!"]

    with pytest.raises(BranchError):
        migrate_flat_messages([{"role": "invalid", "content": "x"}])

    tree = ConversationTree()
    with pytest.raises(BranchError):
        tree.edit_and_branch("missing", "x")
