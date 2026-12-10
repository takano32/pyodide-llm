"""Unit tests for Python conversation history serialization and Markdown export (T915.3.1)."""

from __future__ import annotations

import json

import pytest
from engine.history import (
    SCHEMA_VERSION,
    ChatMessage,
    ChatThread,
    deserialize_history,
    export_history_markdown,
    export_thread_markdown,
    serialize_history,
)


def _sample_threads() -> list[ChatThread]:
    return [
        ChatThread(
            id="thread-1",
            title="日本語テスト会話",
            created_at="2026-12-10T01:00:00Z",
            updated_at="2026-12-10T01:02:00Z",
            model_id="hf-shisa-v2.1c-lfm2-350m-q4",
            messages=[
                ChatMessage(
                    role="user",
                    content="Pyodide で LLM を動かす利点は？",
                    timestamp="2026-12-10T01:00:05Z",
                ),
                ChatMessage(
                    role="assistant",
                    content="ブラウザ完結でプライバシーを守れます。\n\n```python\nprint('ok')\n```",
                    timestamp="2026-12-10T01:00:12Z",
                    model_id="hf-shisa-v2.1c-lfm2-350m-q4",
                    meta={"tokens": 24, "tokens_per_second": 18.5},
                ),
            ],
        ),
        ChatThread(
            id="thread-2",
            title="Math check",
            created_at="2026-12-10T02:00:00Z",
            updated_at="2026-12-10T02:00:30Z",
            messages=[
                ChatMessage(role="user", content="Solve $x^2 = 4$", timestamp="2026-12-10T02:00:01Z"),
                ChatMessage(role="assistant", content="$x = \\pm 2$", timestamp="2026-12-10T02:00:05Z"),
            ],
        ),
    ]


def test_serialize_deserialize_roundtrip() -> None:
    threads = _sample_threads()
    raw = serialize_history(threads, active_thread_id="thread-1", exported_at="2026-12-10T03:00:00Z")
    bundle = deserialize_history(raw)

    assert bundle.schema_version == SCHEMA_VERSION
    assert bundle.exported_at == "2026-12-10T03:00:00Z"
    assert bundle.active_thread_id == "thread-1"
    assert len(bundle.threads) == 2
    assert bundle.threads[0].title == "日本語テスト会話"
    assert bundle.threads[0].messages[1].meta == {"tokens": 24, "tokens_per_second": 18.5}
    assert bundle.threads[1].messages[1].content == "$x = \\pm 2$"


def test_markdown_export_formatting() -> None:
    threads = _sample_threads()
    single = export_thread_markdown(threads[0])
    assert "# 日本語テスト会話" in single
    assert "- Model: `hf-shisa-v2.1c-lfm2-350m-q4`" in single
    assert "## User" in single
    assert "## Assistant (hf-shisa-v2.1c-lfm2-350m-q4)" in single
    assert "```python\nprint('ok')\n```" in single

    combined = export_history_markdown(threads)
    assert "# 日本語テスト会話" in combined
    assert "# Math check" in combined
    assert export_history_markdown([]).startswith("# Conversation History")


@pytest.mark.parametrize(
    "bad_json",
    [
        "",
        "{not valid json",
        "[]",
        json.dumps({"schema_version": 999, "exported_at": "2026-12-10T00:00:00Z", "threads": []}),
        json.dumps({"schema_version": 0, "exported_at": "2026-12-10T00:00:00Z", "threads": []}),
        json.dumps({"schema_version": True, "exported_at": "2026-12-10T00:00:00Z", "threads": []}),
        json.dumps({"schema_version": 1, "exported_at": "2026-12-10T00:00:00Z", "threads": "not-a-list"}),
        json.dumps(
            {
                "schema_version": 1,
                "exported_at": "2026-12-10T00:00:00Z",
                "threads": [
                    {
                        "id": "t1",
                        "title": "Bad role",
                        "created_at": "2026-12-10T00:00:00Z",
                        "updated_at": "2026-12-10T00:00:00Z",
                        "messages": [{"role": "tool", "content": "x", "timestamp": "2026-12-10T00:00:00Z"}],
                    }
                ],
            }
        ),
        json.dumps(
            {
                "schema_version": 1,
                "exported_at": "2026-12-10T00:00:00Z",
                "active_thread_id": "missing-id",
                "threads": [],
            }
        ),
        json.dumps(
            {
                "schema_version": 1,
                "exported_at": "2026-12-10T00:00:00Z",
                "threads": [
                    {"id": "dup", "title": "A", "created_at": "2026-12-10T00:00:00Z", "updated_at": "2026-12-10T00:00:00Z", "messages": []},
                    {"id": "dup", "title": "B", "created_at": "2026-12-10T00:00:00Z", "updated_at": "2026-12-10T00:00:00Z", "messages": []},
                ],
            }
        ),
    ],
)
def test_deserialize_rejects_corrupt_or_invalid_payloads(bad_json: str) -> None:
    with pytest.raises(ValueError):
        deserialize_history(bad_json)
