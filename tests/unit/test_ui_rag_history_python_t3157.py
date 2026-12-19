"""Unit and parity tests for src/python/ui/rag_panel.py and src/python/ui/history_export.py (T3157.1.2)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
PYTHON_ROOT = ROOT / "src" / "python"
if str(PYTHON_ROOT) not in sys.path:
    sys.path.insert(0, str(PYTHON_ROOT))

from engine.history import deserialize_history, export_thread_markdown
from ui.history_export import (
    DEFAULT_TITLE,
    HISTORY_SCHEMA_VERSION,
    build_history_highlight_segments,
    find_history_highlight_ranges,
    format_history_markdown,
    format_thread_html_metadata,
    format_thread_markdown,
    matches_history_query,
    merge_history_threads,
    normalize_history_search_text,
    parse_history_json,
    search_threads,
    search_threads_with_highlights,
    serialize_history_json,
    title_from_prompt,
)
from ui.rag_panel import (
    decide_pdf_ingest_mode,
    embed_lightweight,
    estimate_rag_tokens,
    extract_pdf_plain_text,
    fnv1a_32,
    format_citation_line_range,
    format_rag_byte_size,
    format_rag_doc_summary,
    is_pdf_file,
    plan_chunks,
    plan_rag_doc_list_key_action,
    rank_chunks,
    render_rag_citation_preview_html,
    render_rag_citations_card_html,
    render_rag_doc_chips_html,
    split_chunks_with_lines,
    tokenize_hybrid,
)


def test_rag_pdf_detection_and_ingest_decision() -> None:
    assert is_pdf_file(name="spec.PDF") is True
    assert is_pdf_file(name="notes.txt", mime_type="application/pdf") is True
    assert is_pdf_file(name="notes.md", mime_type="text/markdown") is False

    raw_pdf = b"/Type /Page (WebGPU shader dispatch guide) Tj [(Local ) (RAG test)] TJ"
    extracted = extract_pdf_plain_text(raw_pdf)
    assert extracted["page_count"] == 1
    assert "WebGPU shader dispatch guide" in str(extracted["text"])
    assert "Local RAG test" in str(extracted["text"])

    scanned = decide_pdf_ingest_mode("", page_count=2, preferred_mode="auto", has_vision_model=True)
    assert scanned["selected_mode"] == "vision"
    assert scanned["is_scanned"] is True
    assert scanned["needs_vision_model"] is False

    scanned_no_vision = decide_pdf_ingest_mode("", page_count=1, preferred_mode="auto", has_vision_model=False)
    assert scanned_no_vision["needs_vision_model"] is True

    text_pdf = decide_pdf_ingest_mode("A" * 60, page_count=1, preferred_mode="auto")
    assert text_pdf["selected_mode"] == "rag"
    assert text_pdf["is_scanned"] is False

    forced_rag = decide_pdf_ingest_mode("", page_count=1, preferred_mode="rag")
    assert forced_rag["selected_mode"] == "rag"
    assert forced_rag["recommended_mode"] == "vision"

    forced_vision = decide_pdf_ingest_mode("A" * 60, page_count=1, preferred_mode="vision", has_vision_model=False)
    assert forced_vision["selected_mode"] == "vision"
    assert forced_vision["needs_vision_model"] is True


def test_rag_chunk_planning_tokens_and_embeddings() -> None:
    assert estimate_rag_tokens("") == 0
    assert estimate_rag_tokens("   \n\t") == 0
    assert estimate_rag_tokens("WebGPU shader dispatch") >= 4
    assert estimate_rag_tokens("日本語のテキスト抽出テスト") >= 12

    multiline = "\n".join(f"Line {i + 1}: chunk payload text" for i in range(12))
    spans = split_chunks_with_lines(multiline, chunk_size=90, overlap=20)
    assert len(spans) >= 3
    assert spans[0]["start_line"] == 1
    assert spans[-1]["end_line"] == 12
    assert len(plan_chunks(multiline, chunk_size=90, overlap=20)) == len(spans)
    assert split_chunks_with_lines("   ") == []

    assert fnv1a_32("w:webgpu") > 0
    vec = embed_lightweight("WebGPU int8 GEMV")
    assert len(vec) == 128
    assert abs(sum(x * x for x in vec) - 1.0) < 1e-6
    assert all(x == 0.0 for x in embed_lightweight(""))


def test_rag_search_ranking_modes() -> None:
    chunks = [
        {
            "doc_id": "doc_1",
            "filename": "architecture.md",
            "chunk_index": 0,
            "text": "WebGPU compute shaders run int8 GEMV directly in the browser.",
            "start_line": 1,
            "end_line": 2,
        },
        {
            "doc_id": "doc_2",
            "filename": "gpu.md",
            "chunk_index": 0,
            "text": "WebGPU maxBufferSize 683 MiB on mobile Safari with Qwen3-1.7B.",
            "start_line": 1,
            "end_line": 1,
        },
        {
            "doc_id": "doc_3",
            "filename": "bread.txt",
            "chunk_index": 0,
            "text": "Sourdough bread fermentation requires flour, water, salt, and starter.",
            "start_line": 1,
            "end_line": 1,
        },
    ]
    assert "qwen3-1.7b" in tokenize_hybrid("Qwen3-1.7B")
    assert "日本" in tokenize_hybrid("日本語")
    for mode in ("vector", "hybrid", "hybrid_rerank"):
        hits = rank_chunks("Qwen3-1.7B maxBufferSize", chunks, top_k=2, mode=mode)
        assert len(hits) == 2
        assert hits[0]["filename"] == "gpu.md"
        assert hits[0]["index"] == 1
    assert rank_chunks("", chunks) == []
    assert rank_chunks("test", [], top_k=3) == []


def test_rag_formatting_key_actions_and_xss_escaping() -> None:
    assert format_citation_line_range(1, 5) == "L1–L5"
    assert format_citation_line_range(4, 4) == "L4"
    assert format_citation_line_range(None, 4) == ""

    assert format_rag_byte_size(0) == "0 B"
    assert format_rag_byte_size(-5) == "0 B"
    assert format_rag_byte_size(512) == "512 B"
    assert format_rag_byte_size(1536) == "1.5 KB"
    assert format_rag_byte_size(2 * 1024 * 1024 + 256 * 1024) == "2.3 MB"

    assert format_rag_doc_summary([]) == ""
    assert (
        format_rag_doc_summary([{"doc_id": "d1", "filename": "a.md", "chunk_count": 1, "byte_size": 420, "estimated_tokens": 105}])
        == "1 doc · 1 chunk · 420 B · ~105 tok"
    )

    chips = render_rag_doc_chips_html(
        [{"doc_id": "doc_1", "filename": 'spec<"1">.md', "chunk_count": 2, "byte_size": 1024, "estimated_tokens": 200}]
    )
    assert 'role="listitem"' in chips
    assert 'aria-label="Remove spec&lt;&quot;1&quot;&gt;.md"' in chips
    assert 'data-rag-clear-all="1"' in chips
    assert render_rag_doc_chips_html([]) == ""

    xss_cite = {
        "index": 1,
        "doc_id": "doc_1",
        "filename": "<script>evil.md</script>",
        "chunk_index": 0,
        "score": 0.9123,
        "snippet": "<img src=x onerror=alert(1)>",
        "start_line": 2,
        "end_line": 6,
    }
    preview = render_rag_citation_preview_html(xss_cite)
    assert "L2–L6" in preview
    assert "<script>" not in preview
    assert "&lt;script&gt;evil.md&lt;/script&gt;" in preview

    card = render_rag_citations_card_html([xss_cite])
    assert '<details class="rag-citations-card">' in card
    assert "<img" not in card
    assert render_rag_citations_card_html([]) == ""

    assert plan_rag_doc_list_key_action("ArrowRight", 0, 3, True) == {"handled": True, "action": "focus", "target_index": 1}
    assert plan_rag_doc_list_key_action("Delete", 1, 3, True) == {"handled": True, "action": "remove", "target_index": 1}
    assert plan_rag_doc_list_key_action("Delete", 2, 3, False) == {"handled": False, "action": "none"}
    assert plan_rag_doc_list_key_action("Home", 2, 3, False) == {"handled": True, "action": "focus", "target_index": 0}
    assert plan_rag_doc_list_key_action("End", 0, 3, True) == {"handled": True, "action": "focus", "target_index": 2}


def test_history_title_and_nfkc_search_highlighting() -> None:
    assert title_from_prompt("") == DEFAULT_TITLE
    assert title_from_prompt("```python\nprint('hi')\n```") == "Code (python)"
    assert title_from_prompt("```\nconst x = 1;\n```") == "Code snippet"
    assert (
        title_from_prompt("## **Fix** [WebGPU shader](https://example.com/wgsl) bug", max_chars=80)
        == "Fix WebGPU shader bug"
    )
    assert title_from_prompt("Explain how WebGPU compute shader subgroup reductions improve matrix multiplication", max_chars=40) == (
        "Explain how WebGPU compute shader…"
    )

    assert normalize_history_search_text("ＷｅｂＧＰＵ　１２３") == "webgpu 123"
    assert normalize_history_search_text("ﾊﾟｿｺﾝ") == normalize_history_search_text("パソコン")
    assert normalize_history_search_text("チュートリアル") == normalize_history_search_text("ちゆーとりある")
    assert matches_history_query("ＷｅｂＧＰＵのﾁｭｰﾄﾘｱﾙ", "webgpu") is True
    assert matches_history_query("ローカル環境での推論", "   ") is False

    text = "新しいﾊﾟｿｺﾝとＷｅｂＧＰＵで推論する"
    segments = build_history_highlight_segments(text, "パソコン")
    assert segments == [
        {"text": "新しい", "matched": False},
        {"text": "ﾊﾟｿｺﾝ", "matched": True},
        {"text": "とＷｅｂＧＰＵで推論する", "matched": False},
    ]
    ranges = find_history_highlight_ranges(text, "webgpu")
    assert len(ranges) == 1
    assert text[ranges[0]["start"] : ranges[0]["end"]] == "ＷｅｂＧＰＵ"


def test_history_json_markdown_html_meta_merge_and_engine_parity() -> None:
    thread = {
        "id": "t-1",
        "title": "ブラウザで Pyodide LLM を動かす",
        "created_at": "2026-12-10T09:59:00.000Z",
        "updated_at": "2026-12-10T10:00:00.000Z",
        "model_id": "qwen2.5-0.5b",
        "messages": [
            {"role": "user", "content": "OPFS の手順を教えて", "timestamp": "2026-12-10T09:59:00.000Z"},
            {
                "role": "assistant",
                "content": "<b>キャッシュ</b>をそのまま使えます。",
                "timestamp": "2026-12-10T10:00:00.000Z",
                "model_id": "qwen2.5-0.5b",
                "meta": {"tokensPerSec": 18.4},
            },
        ],
    }
    raw = serialize_history_json([thread], active_thread_id="t-1", exported_at="2026-12-10T10:01:00.000Z")
    parsed = parse_history_json(raw)
    assert parsed["schema_version"] == HISTORY_SCHEMA_VERSION
    assert parsed["active_thread_id"] == "t-1"

    md_ui = format_thread_markdown(thread)
    engine_bundle = deserialize_history(raw)
    md_engine = export_thread_markdown(engine_bundle.threads[0])
    assert md_ui == md_engine
    assert format_history_markdown([]) == "# Conversation History\n\n_No conversations recorded._\n"

    meta = format_thread_html_metadata(thread)
    assert meta["message_count"] == 2
    assert "&lt;b&gt;キャッシュ&lt;/b&gt;" in str(meta["preview"])

    with pytest.raises(ValueError, match="unsupported schema_version"):
        parse_history_json(json.dumps({"schema_version": 99, "exported_at": "2026-12-10T00:00:00Z", "threads": []}))
    with pytest.raises(ValueError, match="duplicate thread id"):
        parse_history_json(json.dumps({"schema_version": 1, "exported_at": "2026-12-10T00:00:00Z", "threads": [thread, thread]}))

    incoming = {
        **thread,
        "title": "Updated Title",
        "updated_at": "2026-12-10T10:05:00.000Z",
        "messages": [
            *thread["messages"],
            {"role": "user", "content": "Q2", "timestamp": "2026-12-10T10:04:00.000Z"},
        ],
    }
    merged = merge_history_threads([thread], [incoming])
    assert merged["added_count"] == 0
    assert merged["updated_count"] == 1
    assert merged["skipped_count"] == 0
    merged_threads = merged["merged"]
    assert isinstance(merged_threads, list)
    assert len(merged_threads[0]["messages"]) == 3

    assert len(search_threads([thread], "opfs")) == 1
    hl = search_threads_with_highlights([thread], "pyodide")
    assert len(hl) == 1
    assert hl[0]["matched_message_count"] == 0
