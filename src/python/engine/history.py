"""Conversation history JSON serialization/deserialization and Markdown export (T915.2).

Schema version 1 is shared 1-to-1 with the browser local store (`src/page/history.ts`) so
exported JSON files round-trip losslessly between Python and the browser UI.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any, cast

SCHEMA_VERSION = 1
VALID_ROLES = frozenset({"user", "assistant", "system"})


@dataclass(frozen=True)
class ChatMessage:
    role: str
    content: str
    timestamp: str
    model_id: str | None = None
    meta: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        if self.role not in VALID_ROLES:
            raise ValueError(f"invalid message role: {self.role!r}")
        if not isinstance(cast(object, self.content), str):
            raise ValueError("message content must be a string")
        if not isinstance(cast(object, self.timestamp), str) or not self.timestamp.strip():
            raise ValueError("message timestamp must be a non-empty string")
        out: dict[str, Any] = {
            "role": self.role,
            "content": self.content,
            "timestamp": self.timestamp,
        }
        if self.model_id is not None:
            out["model_id"] = self.model_id
        if self.meta is not None:
            out["meta"] = self.meta
        return out


def _empty_chat_messages() -> list[ChatMessage]:
    return []


@dataclass
class ChatThread:
    id: str
    title: str
    created_at: str
    updated_at: str
    messages: list[ChatMessage] = field(default_factory=_empty_chat_messages)
    model_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        if not isinstance(cast(object, self.id), str) or not self.id.strip():
            raise ValueError("thread id must be a non-empty string")
        if not isinstance(cast(object, self.title), str) or not self.title.strip():
            raise ValueError("thread title must be a non-empty string")
        if not isinstance(cast(object, self.created_at), str) or not self.created_at.strip():
            raise ValueError("thread created_at must be a non-empty string")
        if not isinstance(cast(object, self.updated_at), str) or not self.updated_at.strip():
            raise ValueError("thread updated_at must be a non-empty string")
        out: dict[str, Any] = {
            "id": self.id,
            "title": self.title,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "messages": [m.to_dict() for m in self.messages],
        }
        if self.model_id is not None:
            out["model_id"] = self.model_id
        return out


@dataclass(frozen=True)
class HistoryBundle:
    schema_version: int
    exported_at: str
    active_thread_id: str | None
    threads: list[ChatThread]


def _utc_now_iso() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def serialize_history(
    threads: Sequence[ChatThread],
    *,
    active_thread_id: str | None = None,
    exported_at: str | None = None,
) -> str:
    """Serialize conversation threads to schema-versioned UTF-8 JSON."""
    seen_ids: set[str] = set()
    serialized_threads: list[dict[str, Any]] = []
    for thread in threads:
        td = thread.to_dict()
        tid = td["id"]
        if tid in seen_ids:
            raise ValueError(f"duplicate thread id: {tid!r}")
        seen_ids.add(tid)
        serialized_threads.append(td)

    if active_thread_id is not None and active_thread_id not in seen_ids:
        raise ValueError(f"active_thread_id {active_thread_id!r} not found in threads")

    payload: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "exported_at": exported_at or _utc_now_iso(),
        "active_thread_id": active_thread_id,
        "threads": serialized_threads,
    }
    return json.dumps(payload, ensure_ascii=False, indent=2)


def _migrate_payload(data: dict[str, Any]) -> dict[str, Any]:
    version = data.get("schema_version")
    if isinstance(version, bool) or not isinstance(version, int):
        raise ValueError("schema_version must be an integer")
    if version < 1 or version > SCHEMA_VERSION:
        raise ValueError(f"unsupported schema_version: {version} (expected 1..{SCHEMA_VERSION})")
    return data


def _parse_message(raw: Any, index: int) -> ChatMessage:
    if not isinstance(raw, dict):
        raise ValueError(f"message[{index}] must be an object")
    raw_dict = cast(dict[str, Any], raw)
    role = raw_dict.get("role")
    if not isinstance(role, str) or role not in VALID_ROLES:
        raise ValueError(f"message[{index}] has invalid role: {role!r}")
    content = raw_dict.get("content")
    if not isinstance(content, str):
        raise ValueError(f"message[{index}] content must be a string")
    timestamp = raw_dict.get("timestamp")
    if not isinstance(timestamp, str) or not timestamp.strip():
        raise ValueError(f"message[{index}] timestamp must be a non-empty string")
    model_id = raw_dict.get("model_id")
    if model_id is not None and not isinstance(model_id, str):
        raise ValueError(f"message[{index}] model_id must be a string or null")
    meta = raw_dict.get("meta")
    if meta is not None and not isinstance(meta, dict):
        raise ValueError(f"message[{index}] meta must be an object or null")
    return ChatMessage(
        role=role,
        content=content,
        timestamp=timestamp,
        model_id=model_id,
        meta=cast(dict[str, Any], meta) if meta is not None else None,
    )


def _parse_thread(raw: Any, index: int) -> ChatThread:
    if not isinstance(raw, dict):
        raise ValueError(f"threads[{index}] must be an object")
    raw_dict = cast(dict[str, Any], raw)
    tid = raw_dict.get("id")
    if not isinstance(tid, str) or not tid.strip():
        raise ValueError(f"threads[{index}].id must be a non-empty string")
    title = raw_dict.get("title")
    if not isinstance(title, str) or not title.strip():
        raise ValueError(f"threads[{index}].title must be a non-empty string")
    created_at = raw_dict.get("created_at")
    if not isinstance(created_at, str) or not created_at.strip():
        raise ValueError(f"threads[{index}].created_at must be a non-empty string")
    updated_at = raw_dict.get("updated_at")
    if not isinstance(updated_at, str) or not updated_at.strip():
        raise ValueError(f"threads[{index}].updated_at must be a non-empty string")
    model_id = raw_dict.get("model_id")
    if model_id is not None and not isinstance(model_id, str):
        raise ValueError(f"threads[{index}].model_id must be a string or null")
    raw_messages = raw_dict.get("messages")
    if not isinstance(raw_messages, list):
        raise ValueError(f"threads[{index}].messages must be a list")
    messages = [_parse_message(m, i) for i, m in enumerate(cast(list[Any], raw_messages))]
    return ChatThread(
        id=tid,
        title=title,
        created_at=created_at,
        updated_at=updated_at,
        messages=messages,
        model_id=model_id,
    )


def deserialize_history(raw: str) -> HistoryBundle:
    """Validate and deserialize a schema-versioned conversation history JSON string."""
    if not isinstance(cast(object, raw), str) or not raw.strip():
        raise ValueError("history JSON must be a non-empty string")
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid history JSON: {exc.msg}") from exc
    if not isinstance(parsed, dict):
        raise ValueError("history JSON root must be an object")

    migrated = _migrate_payload(cast(dict[str, Any], parsed))
    exported_at = migrated.get("exported_at")
    if not isinstance(exported_at, str) or not exported_at.strip():
        raise ValueError("exported_at must be a non-empty string")

    raw_threads = migrated.get("threads")
    if not isinstance(raw_threads, list):
        raise ValueError("threads must be a list")

    threads: list[ChatThread] = []
    seen_ids: set[str] = set()
    for i, item in enumerate(cast(list[Any], raw_threads)):
        thread = _parse_thread(item, i)
        if thread.id in seen_ids:
            raise ValueError(f"duplicate thread id: {thread.id!r}")
        seen_ids.add(thread.id)
        threads.append(thread)

    active_thread_id = migrated.get("active_thread_id")
    if active_thread_id is not None:
        if not isinstance(active_thread_id, str):
            raise ValueError("active_thread_id must be a string or null")
        if active_thread_id not in seen_ids:
            raise ValueError(f"active_thread_id {active_thread_id!r} not found in threads")

    return HistoryBundle(
        schema_version=int(migrated["schema_version"]),
        exported_at=exported_at,
        active_thread_id=active_thread_id,
        threads=threads,
    )


_ROLE_LABELS = {
    "user": "User",
    "assistant": "Assistant",
    "system": "System",
}


def export_thread_markdown(thread: ChatThread) -> str:
    """Format a single conversation thread as clean Markdown."""
    lines: list[str] = [f"# {thread.title}", ""]
    meta_parts: list[str] = [f"- Created: `{thread.created_at}`", f"- Updated: `{thread.updated_at}`"]
    if thread.model_id:
        meta_parts.append(f"- Model: `{thread.model_id}`")
    meta_parts.append(f"- Messages: {len(thread.messages)}")
    lines.extend(meta_parts)
    lines.append("")

    for msg in thread.messages:
        label = _ROLE_LABELS.get(msg.role, msg.role.title())
        heading = f"## {label}"
        if msg.model_id and msg.role == "assistant":
            heading += f" ({msg.model_id})"
        lines.append(heading)
        lines.append(f"*{msg.timestamp}*")
        lines.append("")
        lines.append(msg.content)
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def export_history_markdown(threads: Sequence[ChatThread]) -> str:
    """Format multiple conversation threads as a single Markdown document."""
    if not threads:
        return "# Conversation History\n\n_No conversations recorded._\n"
    return "\n\n".join(export_thread_markdown(t).rstrip() for t in threads) + "\n"
