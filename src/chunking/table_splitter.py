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
from typing import Literal

_SEPARATOR_RE = re.compile(r"^\|?\s*:?-{3,}:?\s*(\|\s*:?-{3,}:?\s*)*\|?\s*$")
_UNESCAPED_PIPE_RE = re.compile(r"(?<!\\)\|")
_EMPTY_OR_DASH_RE = re.compile(r"^[-–—―−•·\s]*$")
_NUMERIC_ONLY_RE = re.compile(r"^[\s$€£¥%().,+\-–—0-9/]+$")
_ALPHA_OR_CJK_RE = re.compile(r"[A-Za-z\u4e00-\u9fff]")
_SUMMARY_ROW_RE = re.compile(
    r"^(?:total|subtotal|sub-total|net\s+cash|net\s+income|net\s+loss|"
    r"gross\s+profit|operating\s+income|income\s+before|小计|合计|总计)\b|"
    r"(?:小计|合计|总计)$",
    re.IGNORECASE,
)
_SUMMARY_PREFIX_RE = re.compile(r"^(?:total|subtotal|sub-total|net)\s+", re.IGNORECASE)
_SECTION_STEM_RE = re.compile(
    r"^(?:assets|liabilities|equity|stockholders|shareholders|cash\s+flows|"
    r"operating|investing|financing|current|non-?current|long-?term|revenues?|"
    r"costs?\s+and\s+expenses?|other\s+income|other\s+expense|segment|geographic|"
    r"supplemental|commitments|note\s+\d|part\s+[ivx\d]|section\s+\d|"
    r"流动资产|非流动资产|流动负债|非流动负债|所有者权益|股东权益|"
    r"经营活动|投资活动|筹资活动|营业成本|营业费用|[一二三四五六七八九十]+、)",
    re.IGNORECASE,
)
_MAJOR_STATEMENT_ANCHOR_RE = re.compile(
    r"^(?:assets|liabilities|stockholders['’]?\s+equity|shareholders['’]?\s+equity|"
    r"equity|cash\s+flows\s+from|operating\s+activities|investing\s+activities|"
    r"financing\s+activities|revenues?|costs?\s+and\s+expenses?|operating\s+expenses?|"
    r"other\s+income|资产|负债|所有者权益|股东权益|经营活动|投资活动|筹资活动)",
    re.IGNORECASE,
)
_WORD_RE = re.compile(r"[a-z0-9\u4e00-\u9fff]+")

RowKind = Literal["group_header", "summary", "data"]
TokenCountFn = Callable[[str], int]
TextSplitFn = Callable[[str, int], list[str]]


def is_table_line(line: str) -> bool:
    stripped = line.strip()
    return stripped.startswith("|") and stripped.endswith("|") and len(stripped) >= 2


def is_separator_line(line: str) -> bool:
    return bool(_SEPARATOR_RE.match(line.strip())) and "-" in line


def split_md_row(row: str) -> list[str]:
    """Split a Markdown table row into raw cell strings, preserving escaped ``\\|``."""
    stripped = row.strip()
    if stripped.startswith("|"):
        stripped = stripped[1:]
    if stripped.endswith("|") and not stripped.endswith("\\|"):
        stripped = stripped[:-1]
    return _UNESCAPED_PIPE_RE.split(stripped)


def classify_table_row(row: str) -> tuple[RowKind, int, str]:
    """Classify a Markdown table row as ``group_header``, ``summary``, or ``data``.

    Returns ``(kind, style_rank, clean_label)`` where ``style_rank`` encodes visual
    hierarchy: ``2`` = bold/ALL-CAPS unindented, ``1`` = normal unindented, ``0`` = indented.
    """
    cells = split_md_row(row)
    if len(cells) < 2:
        return "data", 1, ""

    raw_c0 = cells[0]
    label = raw_c0.strip()
    if not label:
        return "data", 1, ""

    is_bold = (label.startswith("**") and label.endswith("**") and len(label) > 4) or (
        label.startswith("__") and label.endswith("__") and len(label) > 4
    )
    unwrapped = label[2:-2].strip() if is_bold else label
    ends_colon = unwrapped.endswith((":", "："))
    clean = unwrapped.rstrip(":：").strip()
    if not clean:
        return "data", 1, ""

    if _SUMMARY_ROW_RE.search(clean):
        return "summary", 1, clean

    if len(clean) > 120 or not _ALPHA_OR_CJK_RE.search(clean) or _NUMERIC_ONLY_RE.match(clean):
        return "data", 1, clean

    rest = [c.strip() for c in cells[1:]]
    all_empty = all(c == "" for c in rest)
    all_merged_repeat = all(c in {"", label} for c in rest)
    all_empty_or_dash = all(bool(_EMPTY_OR_DASH_RE.match(c)) for c in rest)

    letters = [ch for ch in clean if ch.isalpha()]
    is_all_caps = len(letters) >= 3 and all(ch.isupper() for ch in letters)
    has_cue = ends_colon or is_bold or is_all_caps or bool(_SECTION_STEM_RE.match(clean))

    if all_empty or all_merged_repeat or (all_empty_or_dash and has_cue):
        leading_spaces = len(raw_c0) - len(raw_c0.lstrip(" \t"))
        is_indented = leading_spaces >= 3 or raw_c0.lstrip().lower().startswith("&nbsp;")
        style_rank = 0 if is_indented else (2 if (is_bold or is_all_caps) else 1)
        return "group_header", style_rank, clean

    return "data", 1, clean


@dataclass
class _GroupFrame:
    row: str
    clean_label: str
    style_rank: int
    data_rows_seen: int = 0
    had_child: bool = False


class RowGroupStack:
    """Bounded 2-level row-group hierarchy tracker for financial statement tables."""

    def __init__(self, max_depth: int = 2) -> None:
        self._max_depth = max(1, max_depth)
        self._frames: list[_GroupFrame] = []

    def active_rows(self) -> list[str]:
        return [f.row for f in self._frames]

    @staticmethod
    def _is_peer_major(new_label: str, existing_label: str) -> bool:
        return bool(_MAJOR_STATEMENT_ANCHOR_RE.match(new_label)) and bool(
            _MAJOR_STATEMENT_ANCHOR_RE.match(existing_label)
        )

    def _header_stays_under_top(self, style_rank: int, clean_label: str) -> bool:
        if not self._frames or self._max_depth < 2:
            return False
        top = self._frames[0]
        if self._is_peer_major(clean_label, top.clean_label):
            return False
        if len(self._frames) == 1:
            return (
                top.data_rows_seen == 0
                or style_rank < top.style_rank
                or (top.had_child and style_rank <= top.style_rank)
            )
        child = self._frames[1]
        return style_rank <= child.style_rank

    def preview_prefix(self, kind: RowKind, style_rank: int, clean_label: str) -> list[str]:
        """Return active ancestor header rows to prepend before ``row`` on a new piece."""
        if not self._frames:
            return []
        if kind == "group_header":
            return (
                [self._frames[0].row]
                if self._header_stays_under_top(style_rank, clean_label)
                else []
            )
        return [f.row for f in self._frames]

    @staticmethod
    def _summary_matches(target_words: set[str], frame_label: str) -> bool:
        if not target_words:
            return False
        frame_words = set(_WORD_RE.findall(frame_label.lower()))
        return bool(frame_words) and frame_words.issubset(target_words)

    def advance(self, row: str, kind: RowKind, style_rank: int, clean_label: str) -> None:
        """Update active group stack after placing ``row`` in the output stream."""
        if kind == "group_header":
            frame = _GroupFrame(row=row, clean_label=clean_label, style_rank=style_rank)
            if not self._frames:
                self._frames = [frame]
            elif self._header_stays_under_top(style_rank, clean_label):
                self._frames[0].had_child = True
                self._frames = [self._frames[0], frame]
            else:
                self._frames = [frame]
            return

        for frame in self._frames:
            frame.data_rows_seen += 1

        if kind != "summary" or not self._frames:
            return

        stripped_target = _SUMMARY_PREFIX_RE.sub("", clean_label).strip()
        target_words = set(_WORD_RE.findall(stripped_target.lower()))
        if len(self._frames) >= 2:
            if self._summary_matches(target_words, self._frames[1].clean_label):
                self._frames.pop()
            elif self._summary_matches(target_words, self._frames[0].clean_label):
                self._frames.clear()
            else:
                # Generic Total/Subtotal closes innermost active sub-group
                self._frames.pop()
        else:
            self._frames.pop()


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


def _fit_group_prefix(
    prefix_rows: list[str],
    existing_rows: list[str],
    *,
    count: TokenCountFn,
    max_group_tokens: int,
    available_tokens: int,
) -> tuple[list[str], int]:
    """Select bounded row-group breadcrumb rows that fit both caps without duplicates."""
    if not prefix_rows or max_group_tokens <= 0 or available_tokens <= 0:
        return [], 0
    existing_set = set(existing_rows)
    candidates = [r for r in prefix_rows if r not in existing_set]
    cap = min(max_group_tokens, available_tokens)
    while candidates:
        toks = sum(count(r) + 1 for r in candidates)
        if toks <= cap:
            return candidates, toks
        # Drop outermost ancestor first, keeping the most specific active group header.
        candidates.pop(0)
    return [], 0


def split_table_block(
    block: Block,
    budget: int,
    count: TokenCountFn,
    truncate: Callable[[str, int], str],
    split_text: TextSplitFn,
    row_overlap: int = 0,
    preserve_row_groups: bool = True,
) -> list[str]:
    """Split a table into pieces <= ``budget`` tokens, repeating column & row-group headers."""
    head = _table_head(block, budget, count, truncate)
    head_tokens = count(head) + 1 if head else 0
    row_budget = max(1, budget - head_tokens)
    max_group_tokens = max(0, min(row_budget // 3, budget // 4)) if preserve_row_groups else 0

    def emit(rows: list[str]) -> str:
        return "\n".join([head, *rows]) if head else "\n".join(rows)

    pieces: list[str] = []
    group: list[tuple[str, RowKind]] = []
    group_tokens = 0
    row_stack = RowGroupStack(max_depth=2)

    def flush_group(*, drop_trailing_orphans: bool) -> list[str]:
        nonlocal group, group_tokens
        if not group:
            return []
        emit_entries = list(group)
        if drop_trailing_orphans and preserve_row_groups:
            # Avoid ending a flushed piece with dangling section headers that have 0 rows.
            has_non_header = any(k != "group_header" for _, k in emit_entries)
            if has_non_header:
                while emit_entries and emit_entries[-1][1] == "group_header":
                    emit_entries.pop()
        if emit_entries:
            pieces.append(emit([r for r, _ in emit_entries]))
        flushed_rows = [r for r, _ in emit_entries]
        group, group_tokens = [], 0
        return flushed_rows

    for row in block.lines:
        kind, style_rank, clean_label = (
            classify_table_row(row) if preserve_row_groups else ("data", 1, "")
        )
        prefix_candidates = (
            row_stack.preview_prefix(kind, style_rank, clean_label) if preserve_row_groups else []
        )
        row_tokens = count(row) + 1
        if row_tokens > row_budget:
            # Oversized single row: flush, then split the row itself; each piece keeps headers.
            if group:
                flush_group(drop_trailing_orphans=True)
            prefix_rows, prefix_tokens = _fit_group_prefix(
                prefix_candidates,
                [],
                count=count,
                max_group_tokens=max_group_tokens,
                available_tokens=max(0, row_budget - 1),
            )
            part_budget = max(1, row_budget - prefix_tokens)
            pieces.extend(
                emit([*prefix_rows, part]) for part in split_text(row, part_budget) if part.strip()
            )
            if preserve_row_groups:
                row_stack.advance(row, kind, style_rank, clean_label)
            continue

        if group and group_tokens + row_tokens > row_budget:
            flushed_rows = flush_group(drop_trailing_orphans=True)
            keep = list(flushed_rows[-row_overlap:]) if 0 < row_overlap < len(flushed_rows) else []
            keep_tokens = sum(count(r) + 1 for r in keep)
            while keep and keep_tokens + row_tokens > row_budget:
                dropped = keep.pop(0)
                keep_tokens -= count(dropped) + 1

            prefix_rows, prefix_tokens = _fit_group_prefix(
                prefix_candidates,
                keep,
                count=count,
                max_group_tokens=max_group_tokens,
                available_tokens=max(0, row_budget - keep_tokens - row_tokens),
            )
            group = [
                *((r, "group_header") for r in prefix_rows),
                *((r, "data") for r in keep),
            ]
            group_tokens = prefix_tokens + keep_tokens

        group.append((row, kind))
        group_tokens += row_tokens
        if preserve_row_groups:
            row_stack.advance(row, kind, style_rank, clean_label)

    if group:
        flush_group(drop_trailing_orphans=False)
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
    preserve_row_groups: bool = True,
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
                split_table_block(
                    block,
                    budget,
                    count,
                    truncate,
                    split_prose,
                    row_overlap=row_overlap,
                    preserve_row_groups=preserve_row_groups,
                )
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
