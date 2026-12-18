"""Unit tests for src/python/engine/structured_doc_tables.py (T3135.3.2)."""

from __future__ import annotations

import pytest
from engine.structured_doc_tables import (
    _detect_table_delimiter,
    _format_delimited_row,
    chunk_delimited_table,
)


class TestDetectTableDelimiter:
    def test_detects_comma_and_tab_skipping_blank_lines(self) -> None:
        assert _detect_table_delimiter("\n\n  \na,b,c\n1,2,3") == ","
        assert _detect_table_delimiter("\n\na\tb\tc\n1\t2\t3") == "\t"

    def test_tie_or_empty_defaults_to_comma(self) -> None:
        assert _detect_table_delimiter("") == ","
        assert _detect_table_delimiter("   \n\t ") == ","
        assert _detect_table_delimiter("a,b\tc") == ","


class TestFormatDelimitedRow:
    def test_formats_plain_and_quoted_cells_without_trailing_newline(self) -> None:
        assert _format_delimited_row(["name", "value"], ",") == "name,value"
        assert _format_delimited_row(["a,b", 'say "hi"'], ",") == '"a,b","say ""hi"""'
        assert _format_delimited_row(["col1", "col\t2"], "\t") == 'col1\t"col\t2"'


class TestChunkDelimitedTable:
    def test_invalid_arguments_raise_value_error(self) -> None:
        with pytest.raises(ValueError, match="max_chars must be positive"):
            chunk_delimited_table("a,b\n1,2", max_chars=0)
        with pytest.raises(ValueError, match="max_chars must be positive"):
            chunk_delimited_table("a,b\n1,2", max_chars=-10)
        with pytest.raises(ValueError, match="delimiter must be a single character"):
            chunk_delimited_table("a,b\n1,2", delimiter="")
        with pytest.raises(ValueError, match="delimiter must be a single character"):
            chunk_delimited_table("a,b\n1,2", delimiter="::")

    def test_empty_and_blank_cell_inputs_return_empty_list(self) -> None:
        assert chunk_delimited_table("") == []
        assert chunk_delimited_table("   \n\n  ") == []
        assert chunk_delimited_table(",,,\n , , ") == []

    def test_header_only_returns_single_chunk(self) -> None:
        assert chunk_delimited_table("id,name,score\n") == ["id,name,score"]

    def test_small_table_stays_in_one_chunk(self) -> None:
        csv_text = "id,name\n1,Alice\n2,Bob\n"
        assert chunk_delimited_table(csv_text, max_chars=200) == ["id,name\n1,Alice\n2,Bob"]

    def test_splits_large_table_preserving_header_on_every_chunk(self) -> None:
        header = "id,name"
        rows = [f"{i},person_{i}" for i in range(6)]
        csv_text = "\n".join([header, *rows])
        # header (7) + \n (1) + "0,person_0" (10) = 18; two rows = 29; limit 28 forces 1 row per chunk
        chunks = chunk_delimited_table(csv_text, max_chars=28)
        assert len(chunks) == 6
        for i, chunk in enumerate(chunks):
            lines = chunk.splitlines()
            assert lines[0] == header
            assert lines[1] == rows[i]
            assert len(chunk) <= 28

        # Limit 35 allows 2 data rows per chunk (7 + 1 + 10 + 1 + 10 = 29 <= 35, 3rd row = 40 > 35)
        chunks2 = chunk_delimited_table(csv_text, max_chars=35)
        assert len(chunks2) == 3
        assert all(c.startswith(header + "\n") for c in chunks2)
        assert all(len(c) <= 35 for c in chunks2)

    def test_oversized_single_row_is_not_dropped(self) -> None:
        csv_text = "k,v\n1," + ("x" * 100) + "\n2,short"
        chunks = chunk_delimited_table(csv_text, max_chars=20)
        assert len(chunks) == 2
        assert chunks[0] == "k,v\n1," + ("x" * 100)
        assert chunks[1] == "k,v\n2,short"

    def test_tsv_autodetect_and_custom_delimiter(self) -> None:
        tsv_text = "col_a\tcol_b\n1\talpha\n2\tbeta\n3\tgamma"
        chunks = chunk_delimited_table(tsv_text, max_chars=25)
        assert len(chunks) == 3
        assert chunks[0] == "col_a\tcol_b\n1\talpha"
        assert chunks[1] == "col_a\tcol_b\n2\tbeta"
        assert chunks[2] == "col_a\tcol_b\n3\tgamma"

        semi_text = "a;b\n1;one\n2;two\n3;three"
        chunks_semi = chunk_delimited_table(semi_text, delimiter=";", max_chars=12)
        assert chunks_semi == ["a;b\n1;one", "a;b\n2;two", "a;b\n3;three"]

    def test_quoted_fields_with_commas_quotes_and_newlines_stay_intact(self) -> None:
        csv_text = 'item,note\n1,"hello, world"\n2,"say ""hi""\nline2"\n3,plain'
        chunks = chunk_delimited_table(csv_text, max_chars=30)
        assert len(chunks) == 3
        assert chunks[0] == 'item,note\n1,"hello, world"'
        assert chunks[1] == 'item,note\n2,"say ""hi""\nline2"'
        assert chunks[2] == "item,note\n3,plain"
