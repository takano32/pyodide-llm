"""CSV/TSV header-preserving table chunking helpers."""

import csv
import io

# ---------------------------------------------------------------------------
# CSV / TSV header-preserving table chunker (T2826)
# ---------------------------------------------------------------------------


def _detect_table_delimiter(text: str) -> str:
    first_line = next((line for line in text.splitlines() if line.strip()), "")
    tab_count = first_line.count("\t")
    comma_count = first_line.count(",")
    return "\t" if tab_count > comma_count else ","


def _format_delimited_row(row: list[str], delimiter: str) -> str:
    buf = io.StringIO()
    writer = csv.writer(buf, delimiter=delimiter, lineterminator="")
    writer.writerow(row)
    return buf.getvalue()


def chunk_delimited_table(
    text: str,
    *,
    delimiter: str | None = None,
    max_chars: int = 800,
) -> list[str]:
    """Split CSV or TSV text into chunks while preserving the header row on every chunk."""
    if max_chars <= 0:
        raise ValueError(f"max_chars must be positive, got {max_chars}")
    if not text or not text.strip():
        return []

    delim = delimiter if delimiter is not None else _detect_table_delimiter(text)
    if len(delim) != 1:
        raise ValueError(f"delimiter must be a single character, got {delim!r}")

    rows = [
        row
        for row in csv.reader(io.StringIO(text, newline=""), delimiter=delim)
        if any(cell.strip() for cell in row)
    ]
    if not rows:
        return []

    header_line = _format_delimited_row(rows[0], delim)
    if len(rows) == 1:
        return [header_line]

    chunks: list[str] = []
    current_lines: list[str] = [header_line]
    current_len = len(header_line)

    for row in rows[1:]:
        row_line = _format_delimited_row(row, delim)
        candidate_len = current_len + 1 + len(row_line)
        if len(current_lines) > 1 and candidate_len > max_chars:
            chunks.append("\n".join(current_lines))
            current_lines = [header_line, row_line]
            current_len = len(header_line) + 1 + len(row_line)
        else:
            current_lines.append(row_line)
            current_len = candidate_len

    chunks.append("\n".join(current_lines))
    return chunks
