"""T2826: Unit tests for CSV/TSV header-preserving table chunking (`chunk_delimited_table`)."""

from __future__ import annotations

import csv
import io

import pytest
from engine.structured_doc_parsers import chunk_delimited_table


def test_chunk_delimited_table_empty_and_whitespace() -> None:
    assert chunk_delimited_table("") == []
    assert chunk_delimited_table("   \n\t\r\n  ") == []


def test_chunk_delimited_table_header_only() -> None:
    assert chunk_delimited_table("id,name,score\n") == ["id,name,score"]
    assert chunk_delimited_table("id\tname\tscore") == ["id\tname\tscore"]


def test_chunk_delimited_table_preserves_header_across_csv_chunks() -> None:
    rows = ["id,city,note"] + [f"{i},City{i},Sample note number {i}" for i in range(1, 10)]
    csv_text = "\n".join(rows) + "\n"

    chunks = chunk_delimited_table(csv_text, max_chars=80)
    assert len(chunks) > 1

    reconstructed_data: list[list[str]] = []
    for chunk in chunks:
        lines = chunk.splitlines()
        assert lines[0] == "id,city,note"
        assert len(lines) >= 2
        parsed = list(csv.reader(io.StringIO(chunk)))
        assert parsed[0] == ["id", "city", "note"]
        reconstructed_data.extend(parsed[1:])

    assert len(reconstructed_data) == 9
    assert reconstructed_data[0] == ["1", "City1", "Sample note number 1"]
    assert reconstructed_data[-1] == ["9", "City9", "Sample note number 9"]


def test_chunk_delimited_table_auto_detects_tsv_and_preserves_header() -> None:
    rows = ["lang\tmodel\tparams"] + [f"ja\tmodel-{i}\t{i}B" for i in range(1, 7)]
    tsv_text = "\n".join(rows)

    chunks = chunk_delimited_table(tsv_text, max_chars=55)
    assert len(chunks) > 1
    for chunk in chunks:
        parsed = list(csv.reader(io.StringIO(chunk), delimiter="\t"))
        assert parsed[0] == ["lang", "model", "params"]
        assert len(parsed) >= 2


def test_chunk_delimited_table_handles_quoted_commas_and_oversized_row() -> None:
    csv_text = (
        'name,location,description\n'
        '"Alpha","Sakura, Chiba","Primary campus, East"\n'
        '"Beta","Tokyo, Japan","Secondary site with a very long description exceeding max_chars"\n'
        '"Gamma","Osaka, Japan","Short"\n'
    )
    chunks = chunk_delimited_table(csv_text, max_chars=75)
    assert len(chunks) == 3

    all_rows: list[list[str]] = []
    for chunk in chunks:
        parsed = list(csv.reader(io.StringIO(chunk)))
        assert parsed[0] == ["name", "location", "description"]
        assert len(parsed) == 2
        all_rows.extend(parsed[1:])

    assert all_rows[0] == ["Alpha", "Sakura, Chiba", "Primary campus, East"]
    assert all_rows[1][1] == "Tokyo, Japan"
    assert all_rows[2] == ["Gamma", "Osaka, Japan", "Short"]


def test_chunk_delimited_table_validates_arguments() -> None:
    with pytest.raises(ValueError, match="max_chars"):
        chunk_delimited_table("a,b\n1,2\n", max_chars=0)
    with pytest.raises(ValueError, match="delimiter"):
        chunk_delimited_table("a,b\n1,2\n", delimiter="||")
