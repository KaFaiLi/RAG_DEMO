"""Shared rendering of large tabular data (XLSX sheets, CSV files) into windowed Markdown."""

from __future__ import annotations

from collections.abc import Sequence

from src.preprocessing.ocr_parser import rows_to_markdown_table

# Short banners (report title / units line) are repeated in every window; long ones only once.
MAX_REPEATED_PREAMBLE_CHARS = 200


def render_windowed_table(
    heading: str,
    header_row: Sequence[str],
    data_rows: Sequence[Sequence[str]],
    max_rows: int,
    preamble: str = "",
) -> list[str]:
    """Render a table as one or more ``heading`` sections of at most ``max_rows`` data rows.

    Every window repeats ``header_row``, and gets ``(Rows a-b of n)`` appended to its heading
    when the table needs more than one window. The ``preamble`` is repeated in every window
    when it is short, otherwise only in the first.
    """
    max_rows = max(1, max_rows)
    total = len(data_rows)
    preamble = preamble.strip()
    repeat = len(preamble) <= MAX_REPEATED_PREAMBLE_CHARS
    sections: list[str] = []
    for start in range(0, max(total, 1), max_rows):
        end = min(start + max_rows, total)
        label = heading if total <= max_rows else f"{heading} (Rows {start + 1}-{end} of {total})"
        table = rows_to_markdown_table([list(header_row), *[list(r) for r in data_rows[start:end]]])
        pre = f"{preamble}\n\n" if preamble and (repeat or start == 0) else ""
        sections.append(f"{label}\n\n{pre}{table}".rstrip())
    return sections


def render_windowed_lines(
    heading: str, rows: Sequence[Sequence[str]], max_rows: int, preamble: str = ""
) -> list[str]:
    """Render header-less / single-column data as plain ``a | b`` lines in row windows."""
    max_rows = max(1, max_rows)
    lines = [" | ".join(c for c in row if c) for row in rows]
    lines = [ln for ln in lines if ln]
    total = len(lines)
    preamble = preamble.strip()
    sections: list[str] = []
    for start in range(0, max(total, 1), max_rows):
        end = min(start + max_rows, total)
        label = heading if total <= max_rows else f"{heading} (Rows {start + 1}-{end} of {total})"
        pre = f"{preamble}\n\n" if preamble and start == 0 else ""
        sections.append(f"{label}\n\n{pre}" + "\n".join(lines[start:end]))
    return sections
