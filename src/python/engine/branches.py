"""Conversation branching tree, Prefix KV rewind offset, and flat-history migration (T949.1)."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import cast

TREE_SCHEMA_VERSION = 1
VALID_ROLES = frozenset({"user", "assistant", "system"})


class BranchError(ValueError):
    """Raised on invalid branch node, role, or serialization payload."""


@dataclass
class BranchNode:
    id: str
    parent_id: str | None
    role: str
    content: str
    timestamp: str
    token_count: int = 0
    children_ids: list[str] = field(default_factory=lambda: list[str]())

    def to_dict(self) -> dict[str, object]:
        return {
            "id": self.id,
            "parent_id": self.parent_id,
            "role": self.role,
            "content": self.content,
            "timestamp": self.timestamp,
            "token_count": self.token_count,
            "children_ids": list(self.children_ids),
        }


class ConversationTree:
    """Tree of conversation turns supporting edit/regenerate branching and active-path tracking."""

    def __init__(self) -> None:
        self.nodes: dict[str, BranchNode] = {}
        self.root_ids: list[str] = []
        self.active_child_by_parent: dict[str | None, str] = {}
        self.active_leaf_id: str | None = None
        self._seq = 0

    def _next_id(self) -> str:
        self._seq += 1
        while f"n{self._seq}" in self.nodes:
            self._seq += 1
        return f"n{self._seq}"

    def add_message(
        self,
        parent_id: str | None,
        role: str,
        content: str,
        timestamp: str | None = None,
        token_count: int = 0,
        node_id: str | None = None,
    ) -> BranchNode:
        if role not in VALID_ROLES:
            raise BranchError(f"Invalid role: {role!r}")
        if not isinstance(cast(object, content), str):
            raise BranchError("content must be a string")
        if token_count < 0:
            raise BranchError("token_count must be non-negative")
        if parent_id is not None and parent_id not in self.nodes:
            raise BranchError(f"Unknown parent_id: {parent_id!r}")

        nid = node_id if node_id else self._next_id()
        if nid in self.nodes:
            raise BranchError(f"Duplicate node_id: {nid!r}")
        ts = timestamp or datetime.now(UTC).isoformat()
        node = BranchNode(
            id=nid,
            parent_id=parent_id,
            role=role,
            content=content,
            timestamp=ts,
            token_count=int(token_count),
        )
        self.nodes[nid] = node
        if parent_id is None:
            self.root_ids.append(nid)
        else:
            self.nodes[parent_id].children_ids.append(nid)
        self.active_child_by_parent[parent_id] = nid
        self.active_leaf_id = nid
        return node

    def edit_and_branch(
        self,
        target_node_id: str,
        new_content: str,
        timestamp: str | None = None,
        token_count: int = 0,
    ) -> BranchNode:
        """Create a sibling branch for an edited user/system message and activate it."""
        if target_node_id not in self.nodes:
            raise BranchError(f"Unknown node_id: {target_node_id!r}")
        target = self.nodes[target_node_id]
        return self.add_message(
            parent_id=target.parent_id,
            role=target.role,
            content=new_content,
            timestamp=timestamp,
            token_count=token_count,
        )

    def regenerate_branch(
        self,
        assistant_node_id: str,
        new_content: str,
        timestamp: str | None = None,
        token_count: int = 0,
    ) -> BranchNode:
        """Create a sibling assistant response branch under the same parent."""
        if assistant_node_id not in self.nodes:
            raise BranchError(f"Unknown node_id: {assistant_node_id!r}")
        target = self.nodes[assistant_node_id]
        if target.role != "assistant":
            raise BranchError("regenerate_branch requires an assistant node")
        return self.add_message(
            parent_id=target.parent_id,
            role="assistant",
            content=new_content,
            timestamp=timestamp,
            token_count=token_count,
        )

    def _siblings_of(self, node_id: str) -> list[str]:
        if node_id not in self.nodes:
            raise BranchError(f"Unknown node_id: {node_id!r}")
        parent_id = self.nodes[node_id].parent_id
        return self.root_ids if parent_id is None else self.nodes[parent_id].children_ids

    def get_sibling_info(self, node_id: str) -> tuple[int, int]:
        """Return 1-based (current_index, total_siblings) for node_id."""
        siblings = self._siblings_of(node_id)
        return siblings.index(node_id) + 1, len(siblings)

    def _descend_to_leaf(self, start_id: str) -> str:
        cur = start_id
        while True:
            node = self.nodes[cur]
            if not node.children_ids:
                return cur
            preferred = self.active_child_by_parent.get(cur)
            if preferred in node.children_ids:
                cur = preferred
            else:
                cur = node.children_ids[-1]
                self.active_child_by_parent[cur] = cur
        return cur

    def switch_sibling(self, node_id: str, delta: int) -> BranchNode:
        """Switch to sibling at (index + delta) mod total and update active path."""
        siblings = self._siblings_of(node_id)
        idx = siblings.index(node_id)
        next_idx = (idx + delta) % len(siblings)
        chosen_id = siblings[next_idx]
        parent_id = self.nodes[chosen_id].parent_id
        self.active_child_by_parent[parent_id] = chosen_id
        self.active_leaf_id = self._descend_to_leaf(chosen_id)
        return self.nodes[chosen_id]

    def path_to(self, node_id: str | None) -> list[BranchNode]:
        if node_id is None:
            return []
        if node_id not in self.nodes:
            raise BranchError(f"Unknown node_id: {node_id!r}")
        chain: list[BranchNode] = []
        cur: str | None = node_id
        seen: set[str] = set()
        while cur is not None:
            if cur in seen:
                raise BranchError("Cycle detected in conversation tree")
            seen.add(cur)
            node = self.nodes[cur]
            chain.append(node)
            cur = node.parent_id
        chain.reverse()
        return chain

    def active_path(self) -> list[BranchNode]:
        """Return the ordered root->leaf message list for the currently active branch."""
        return self.path_to(self.active_leaf_id)

    def compute_kv_rewind_offset(self, from_node_id: str | None, to_node_id: str | None) -> dict[str, int]:
        """Compute common prefix depth and token count to retain when switching branches (T949.1.2)."""
        path_a = self.path_to(from_node_id)
        path_b = self.path_to(to_node_id)
        lca_depth = 0
        kept_tokens = 0
        for na, nb in zip(path_a, path_b, strict=False):
            if na.id != nb.id:
                break
            lca_depth += 1
            kept_tokens += na.token_count
        return {
            "lca_depth": lca_depth,
            "kept_tokens": kept_tokens,
            "rewind_to_message_index": max(0, lca_depth - 1),
        }

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": TREE_SCHEMA_VERSION,
            "root_ids": list(self.root_ids),
            "active_leaf_id": self.active_leaf_id,
            "active_child_by_parent": {
                ("__root__" if k is None else k): v
                for k, v in self.active_child_by_parent.items()
            },
            "nodes": [self.nodes[k].to_dict() for k in sorted(self.nodes.keys())],
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, object]) -> ConversationTree:
        version = raw.get("schema_version")
        if version != TREE_SCHEMA_VERSION:
            raise BranchError(f"Unsupported tree schema_version: {version!r}")
        nodes_raw = raw.get("nodes")
        if not isinstance(nodes_raw, list):
            raise BranchError("nodes must be a list")

        tree = cls()
        for raw_item in cast(list[object], nodes_raw):
            if not isinstance(raw_item, Mapping):
                raise BranchError("node entry must be an object")
            item = cast(Mapping[str, object], raw_item)
            nid = item.get("id")
            parent_id = item.get("parent_id")
            role = item.get("role")
            content = item.get("content")
            timestamp = item.get("timestamp")
            token_count = item.get("token_count", 0)
            children_ids = item.get("children_ids", [])
            if not isinstance(nid, str) or not nid:
                raise BranchError("node id must be a non-empty string")
            if parent_id is not None and not isinstance(parent_id, str):
                raise BranchError("parent_id must be string or null")
            if not isinstance(role, str) or role not in VALID_ROLES:
                raise BranchError(f"invalid role: {role!r}")
            if not isinstance(content, str):
                raise BranchError("content must be a string")
            if not isinstance(timestamp, str) or not timestamp:
                raise BranchError("timestamp must be a non-empty string")
            if isinstance(token_count, bool) or not isinstance(token_count, int) or token_count < 0:
                raise BranchError("token_count must be a non-negative integer")
            if not isinstance(children_ids, list):
                raise BranchError("children_ids must be a list of strings")
            children_list: list[str] = []
            for c in cast(list[object], children_ids):
                if not isinstance(c, str):
                    raise BranchError("children_ids must be a list of strings")
                children_list.append(c)

            tree.nodes[nid] = BranchNode(
                id=nid,
                parent_id=parent_id,
                role=role,
                content=content,
                timestamp=timestamp,
                token_count=token_count,
                children_ids=children_list,
            )

        root_ids = raw.get("root_ids", [])
        if not isinstance(root_ids, list):
            raise BranchError("invalid root_ids")
        roots_list: list[str] = []
        for r in cast(list[object], root_ids):
            if not isinstance(r, str) or r not in tree.nodes:
                raise BranchError("invalid root_ids")
            roots_list.append(r)
        tree.root_ids = roots_list

        ac_raw = raw.get("active_child_by_parent", {})
        if isinstance(ac_raw, Mapping):
            for k, v in cast(Mapping[object, object], ac_raw).items():
                if isinstance(k, str) and isinstance(v, str) and v in tree.nodes:
                    key = None if k == "__root__" else k
                    tree.active_child_by_parent[key] = v

        leaf = raw.get("active_leaf_id")
        if leaf is not None and (not isinstance(leaf, str) or leaf not in tree.nodes):
            raise BranchError("invalid active_leaf_id")
        tree.active_leaf_id = leaf
        tree._seq = len(tree.nodes)
        return tree


def serialize_tree_json(tree: ConversationTree) -> str:
    return json.dumps(tree.to_dict(), ensure_ascii=False, separators=(",", ":"), sort_keys=True)


def deserialize_tree_json(text: str) -> ConversationTree:
    try:
        raw = json.loads(text)
    except json.JSONDecodeError as exc:
        raise BranchError(f"Invalid tree JSON: {exc.msg}") from exc
    if not isinstance(raw, Mapping):
        raise BranchError("Tree JSON must be an object")
    raw_map = cast(Mapping[str, object], raw)
    if "nodes" in raw_map and "schema_version" in raw_map:
        return ConversationTree.from_dict(raw_map)
    msgs = raw_map.get("messages")
    if isinstance(msgs, list):
        return migrate_flat_messages(cast(Sequence[Mapping[str, object]], msgs))
    raise BranchError("Unrecognized conversation payload")


def migrate_flat_messages(messages: Sequence[Mapping[str, object]]) -> ConversationTree:
    """Migrate a legacy flat message list into a linear ConversationTree (T949.1.3)."""
    tree = ConversationTree()
    parent_id: str | None = None
    for msg in messages:
        role = msg.get("role")
        content = msg.get("content")
        ts = msg.get("timestamp")
        toks = msg.get("token_count", 0)
        if not isinstance(role, str) or not isinstance(content, str):
            raise BranchError("Flat message must have string role and content")
        ts_str = ts if isinstance(ts, str) and ts else datetime.now(UTC).isoformat()
        tok_int = toks if isinstance(toks, int) and not isinstance(toks, bool) and toks >= 0 else 0
        node = tree.add_message(parent_id=parent_id, role=role, content=content, timestamp=ts_str, token_count=tok_int)
        parent_id = node.id
    return tree
