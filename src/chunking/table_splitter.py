"""Markdown-table-aware block segmentation and splitting.

Tables are split on row boundaries only, and every resulting piece repeats the table's
header row + separator row. This keeps column semantics in every parent/child chunk, which
matters for both dense embeddings and BM25 on financial tables (``| Revenue | 245,122 |`` is
meaningless without ``| Line item | FY2025 |``).
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass, field

_SEPARATOR_RE = re.compile(r"^\|?\s*:?-{3,}:?\s*(\|\s*:?-{3,}:?\s*)*\|?\s*$")

TokenCountFn = Callable[[str], int]
TextSplitFn = Callable[[str, int], list[str]]


def is_table_line(line: str) -> bool:
    stripped = line.strip()
    return stripped.startswith("|") and stripped.endswith("|") and len(stripped) >= 2


def is_separator_line(line: str) -> bool:
    return bool(_SEPARATOR_RE.match(line.strip())) and "-" in line


@dataclass
class Block:
    """A contiguous run of prose lines or Markdown table lines."""

    kind: str  # "prose" | "table"
    lines: list[str] = field(default_factory=list)
    header: str | None = None  # header row (tables only)
    separator: str | None = None  # separator row (tables only)

    @property
    def text(self) -> str:
        if self.kind == "table":
            head = [h for h in (self.header, self.separator) if h]
            return "\n".join([*head, *self.lines])
        return "\n".join(self.lines)


def segment_blocks(text: str) -> list[Block]:
    """Split text into ordered prose and table blocks.

    A table starts at a ``|...|`` line followed by a ``| --- |`` separator line. Runs of
    ``|...|`` lines without a separator are kept as header-less tables so rows stay atomic.
    """
    lines = text.split("\n")
    blocks: list[Block] = []
    i = 0
    n = len(lines)
    while i < n:
        line = lines[i]
        if is_table_line(line):
            block = Block(kind="table")
            if i + 1 < n and is_separator_line(lines[i + 1]) and not is_separator_line(line):
                block.header = line
                block.separator = lines[i + 1]
                i += 2
            while i < n and is_table_line(lines[i]):
                block.lines.append(lines[i])
                i += 1
            blocks.append(block)
            continue
        if blocks and blocks[-1].kind == "prose":
            blocks[-1].lines.append(line)
        else:
            blocks.append(Block(kind="prose", lines=[line]))
        i += 1
    # Drop prose blocks that are only whitespace, but keep internal blank lines elsewhere.
    return [b for b in blocks if b.kind == "table" or "\n".join(b.lines).strip()]


def _compact_separator(header: str) -> str:
    cols = max(1, header.strip().strip("|").count("|") + 1)
    return "|" + "---|" * cols


def _table_head(
    block: Block, budget: int, count: TokenCountFn, truncate: Callable[[str, int], str]
) -> str:
    """Header + separator, shrunk so it never consumes more than half of ``budget``."""
    if not block.header:
        return ""
    limit = max(1, budget // 2)
    sep = block.separator or _compact_separator(block.header)
    head = f"{block.header}\n{sep}"
    if count(head) <= limit:
        return head
    sep = _compact_separator(block.header)
    head = f"{block.header}\n{sep}"
    if count(head) <= limit:
        return head
    room = max(1, limit // 2)
    short_hdr = f"{truncate(block.header, room)} …|"
    short_sep = _compact_separator(short_hdr)
    if count(f"{short_hdr}\n{short_sep}") <= limit:
        return f"{short_hdr}\n{short_sep}"
    return f"{short_hdr}\n|---|"


def split_table_block(
    block: Block,
    budget: int,
    count: TokenCountFn,
    truncate: Callable[[str, int], str],
    split_text: TextSplitFn,
    row_overlap: int = 0,
) -> list[str]:
    """Split a table into pieces <= ``budget`` tokens, each repeating the header."""
    head = _table_head(block, budget, count, truncate)
    head_tokens = count(head) + 1 if head else 0
    row_budget = max(1, budget - head_tokens)

    def emit(rows: list[str]) -> str:
        return "\n".join([head, *rows]) if head else "\n".join(rows)

    pieces: list[str] = []
    group: list[str] = []
    group_tokens = 0
    for row in block.lines:
        row_tokens = count(row) + 1
        if row_tokens > row_budget:
            # Oversized single row: flush, then split the row itself; each piece keeps the header.
            if group:
                pieces.append(emit(group))
                group, group_tokens = [], 0
            pieces.extend(emit([part]) for part in split_text(row, row_budget) if part.strip())
            continue
        if group and group_tokens + row_tokens > row_budget:
            pieces.append(emit(group))
            keep = list(group[-row_overlap:]) if 0 < row_overlap < len(group) else []
            keep_tokens = sum(count(r) + 1 for r in keep)
            while keep and keep_tokens + row_tokens > row_budget:
                dropped = keep.pop(0)
                keep_tokens -= count(dropped) + 1
            group = keep
            group_tokens = keep_tokens
        group.append(row)
        group_tokens += row_tokens
    if group:
        pieces.append(emit(group))
    if not pieces and head:
        pieces.append(head)

    # Safety: per-row counting can drift slightly from joined counting; re-split offenders.
    bounded: list[str] = []
    for piece in pieces:
        if count(piece) <= budget:
            bounded.append(piece)
            continue
        body = piece[len(head) + 1 :] if head and piece.startswith(head) else piece
        bounded.extend(emit([part]) for part in split_text(body, row_budget) if part.strip())
    return bounded


def split_structured_text(
    text: str,
    budget: int,
    count: TokenCountFn,
    truncate: Callable[[str, int], str],
    split_prose: TextSplitFn,
    table_aware: bool = True,
    row_overlap: int = 0,
) -> list[str]:
    """Split text into pieces <= ``budget`` tokens; tables are split row-wise with headers.

    Prose and table units are packed greedily, so a short lead-in line (e.g. a table title)
    stays in the same piece as the first table rows.
    """
    if not text.strip():
        return []
    if count(text) <= budget:
        return [text.strip()]

    blocks = segment_blocks(text) if table_aware else [Block(kind="prose", lines=[text])]
    units: list[str] = []
    for block in blocks:
        if block.kind == "table":
            units.extend(
                split_table_block(block, budget, count, truncate, split_prose, row_overlap)
            )
        else:
            prose = block.text.strip()
            if not prose:
                continue
            if count(prose) <= budget:
                units.append(prose)
            else:
                units.extend(p.strip() for p in split_prose(prose, budget) if p.strip())

    packed: list[str] = []
    for unit in units:
        if packed:
            candidate = f"{packed[-1]}\n\n{unit}"
            if count(candidate) <= budget:
                packed[-1] = candidate
                continue
        packed.append(unit)
    return packed
