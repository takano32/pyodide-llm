"""T1258: Unit tests for PDF Vision vs RAG auto-detection and override policy."""

import pytest
from engine.mmproj_budget import PDF_SCAN_MIN_CHARS_PER_PAGE, classify_pdf_ingest_mode


def test_scanned_pdf_auto_routes_to_vision() -> None:
    res = classify_pdf_ingest_mode("", page_count=3, has_vision_model=True)
    assert res["is_scanned"] is True
    assert res["selected_mode"] == "vision"
    assert res["recommended_mode"] == "vision"
    assert res["needs_vision_model"] is False
    assert res["reason"] == "auto_scanned_to_vision"


def test_scanned_pdf_without_vision_flags_needs_vision_model() -> None:
    res = classify_pdf_ingest_mode("   \n\t ", page_count=2, has_vision_model=False)
    assert res["is_scanned"] is True
    assert res["selected_mode"] == "vision"
    assert res["needs_vision_model"] is True
    assert res["reason"] == "auto_scanned_vision_required"


def test_text_pdf_auto_routes_to_rag() -> None:
    text = "Quarterly engineering benchmark report with detailed WebGPU latency analysis." * 4
    res = classify_pdf_ingest_mode(text, page_count=2, has_vision_model=True)
    assert res["is_scanned"] is False
    assert res["selected_mode"] == "rag"
    assert res["recommended_mode"] == "rag"
    assert res["chars_per_page"] >= PDF_SCAN_MIN_CHARS_PER_PAGE
    assert res["reason"] == "auto_text_to_rag"


def test_manual_overrides_respected_with_sparse_warning() -> None:
    rag_override = classify_pdf_ingest_mode("abc", page_count=1, preferred_mode="rag")
    assert rag_override["selected_mode"] == "rag"
    assert rag_override["recommended_mode"] == "vision"
    assert rag_override["reason"] == "manual_rag_sparse_warning"

    vision_override = classify_pdf_ingest_mode("x" * 200, page_count=1, preferred_mode="vision", has_vision_model=True)
    assert vision_override["selected_mode"] == "vision"
    assert vision_override["is_scanned"] is False
    assert vision_override["reason"] == "manual_vision"


def test_invalid_inputs_rejected() -> None:
    with pytest.raises(ValueError, match="page_count"):
        classify_pdf_ingest_mode("hello", page_count=0)
    with pytest.raises(ValueError, match="preferred_mode"):
        classify_pdf_ingest_mode("hello", page_count=1, preferred_mode="invalid")
